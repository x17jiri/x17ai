# Backward kernel status

## Ungated projections

The [Rust runner](../src/main.rs) computes both FFN weight gradients and
the gradient of the FFN preactivations. Neither branch produces a complete
input gradient yet. Attention backward is pending.

The runner tests the branches independently with the same input `X`.
A seeded FP8 tensor `ffn_d_y_f8.safetensors` supplies the incoming
`dY [T, D]` in place of the future AttnRes gradient.

### Implemented and checked

`T` is the token count, `D = MODEL_DIM` and `H = F_WIDTH`. FP8 means
E4M3. The projection weights and `X` use INT8 at ×8. Weight gradients
are with respect to the decoded weights.

| Kernel | Incoming gradient | Data from forward | Stored outputs |
|---|---|---|---|
| [`ffn_d_y_weights`](../cuda/gemm_b32.cuh) | `dY` FP8 | GeGLU output `F` FP8 | `dW_y` FP32 `[D, H]` |
| [`ffn_d_f`](../cuda/geglu_bwd_f8.cuh) | `dY` FP8 | `W_y` INT8 and `ffn_f_backvec` FP8 | `ffn_d_f_pregate` FP8 `[T, 2H]` |
| [`ffn_d_f_weights`](../cuda/gemm_b32.cuh) | `ffn_d_f_pregate` FP8 | `X` INT8 | `dW_f` FP32 `[2H, D]` |

```text
dY ──┬── ffn_d_y_weights ── dW_y
     └── ffn_d_f ── dZ
                    ├── ffn_d_f_weights ── dW_f
                    └── input gradient ── dX (pending)
```

`dZ` denotes `ffn_d_f_pregate`. The [GEMM template](../templates/basic_gemm/common.cuh)
uses BF16 operands and FP32 accumulation for all three backward GEMMs.
`GeGluBackwardWriter` keeps `dF` in registers and multiplies each value by
the two cached factors `[u × GELU′(g), GELU(g)]` to produce `dZ`. The runner
keeps the cache and `dZ` in separate buffers for verification.
Both weight gradients use `b32::ScaledMatrixWriter` to undo the even/odd
split on both axes and apply the projection scale. See the
[backward equations](design.md#ffn-output-weight-gradient) for details.

## Vocabulary input gradient

The [Rust graph](../src/vocab.rs) launches the [vocabulary kernel](../cuda/vocab_fwd_dx.cuh)
after the final AttnRes. The kernel computes
`g = (P @ W - W[target]) / sqrt(D)` with running-maximum U8 rounding
for the weighted sum. Before storing FP8 E4M3, it normalizes each token
independently across all 2,048 channels in FP32.

```text
dX[t] = g[t] / sqrt(mean(g[t]²) + 2⁻⁷⁰)
```

The kernel subtracts the target directly in INT8 weight code units.
The common factor `1 / (8 * sqrt(D))` cancels during normalization, so
only the epsilon needs a compile-time adjustment by `8² * D`.
The kernel discards the original magnitude. A zero gradient stays zero.
Loss and log-sum-exp remain FP32.

**If training fails to converge**, compare against a fixed loss scale that
preserves relative token magnitudes. Per-token normalization can amplify
small gradients and change the direction of a summed weight gradient.
With Full AttnRes, also check whether independently normalizing different
paths changes their relative contributions to shared history gradients.
Lion's sign update can change when these sums change direction.

## Vocabulary weight gradient

The [dW kernel](../cuda/vocab_dw.cuh) uses the same INT8 inputs
and output weights as [forward + dX](../cuda/vocab_fwd_dx.cuh). It reads
the saved FP32 base-2 log-sum-exp `L` and the target IDs. For decoded
operands and summed cross-entropy, the reference equations are

```text
S = (W @ Xᵀ) * log2(e) / sqrt(D)
P[word,t] = exp2(S[word,t] - L[t])
dS[word,t] = P[word,t] - (word == target[t])
dW = (dS @ X) / sqrt(D)
```

Here `dS` denotes the gradient of the original natural logits. Vocabulary
`L` contains no factor of 255. The [shared MMA helpers](../cuda/vocab_common.cuh)
keep eight weight rows in registers and stream 16 tokens at a time.
Each word gets its own signed INT8 scale from the largest absolute `dS`
in those 16 tokens. The second MMA multiplies the codes by INT8 X. Each
tile's contribution is rescaled into the FP32 accumulator before adding
the next tile. The reference path writes FP32 `[32768, 2048]` (256 MiB). The per-token
RMS normalization used for dX does not affect dW.

### Fused Lion update

Run `backward_lion` after `forward_dx` has finished using the old weights.
Each block owns eight complete vocabulary rows, so it can update them in
place after reducing over all tokens. The [Lion epilogue](../cuda/lion.cuh)
uses the INT8 weights and FP32 gradients already in registers. It reads
the remainder and momentum, then overwrites all three buffers. This skips
the global dW allocation and updates once per sequence.

The INT8 code and INT16 remainder together represent the master weight.
The benchmark preserves the remainder from the initial random weights
and starts with zero BF16 momentum. Save all three buffers to resume training.

```text
W_master = (65536 * W_i8 + remainder) / 524288
direction = sign(beta1 * m + (1 - beta1) * dW)
delta = lr * (direction + decay * W_master)
m_next = BF16(beta2 * m + (1 - beta2) * dW)
```

Compute the update in FP32, round `delta` to the nearest multiple of
2⁻¹⁹ and subtract it from the master. Clip to ±127/8, then split the result
into the nearest INT8 ×8 code and signed remainder. Halfway cases use the
higher code. Updates smaller than 2⁻²⁰ round to zero. Check this threshold
when choosing the end of the learning rate schedule.

## Full AttnRes backward

The [CUDA kernel](../cuda/attnres_bwd_f8.cuh) processes one depth per
call. The [stack graph](../src/stack.rs) runs the last step with `--lion`.
The vocabulary head supplies FP8 `dX[64]`, and the step produces FP8
`dY[64]` for the final FFN and FP32 `dQ[63]` for the vocabulary query.
Going further requires the FFN input gradient. The isolated test supplies
independent upstream gradients at every depth.

Number sources from the embedding at 0 to the final FFN at 64. Receiver
`j > 0` uses query row `j - 1` to mix sources `0..j` inclusive.
Receiver 0 uses only the embedding. For one token, let `Y_i` be the
decoded E4M3 source, `r_i = rrms_i / log2(e)` and `K_i = r_i × Y_i`.
Using the [folded offset](design.md#folded-offset-for-replay), compute

```text
w_00 = r_0
w_ji = exp2(dot(Q[j-1], K_i) × log2(e) - saved_m[j-1])  for j > 0
X_j  = sum(i <= j, w_ji × Y_i)
G_j  = dX_j - X_j × mean(dX_j × X_j)
dS_ji = w_ji × dot(G_j, Y_i)                             for j > 0
dQ[j-1] = sum(tokens, i <= j, dS_ji × K_i)              for j > 0
dK_i = sum(j >= max(1,i), dS_ji × Q[j-1])
dY_i = sum(j >= i, w_ji × G_j) + r_i × (dK_i - K_i × mean(dK_i × K_i))
```

Means are over channels. The kernel reconstructs X in FP32 before
rounding and treats quantization as straight-through. The folded weights
already carry the output RMS multiplier. As in attention, ignore the tiny
dependence of epsilon on the maximum shift. At depth one, the embedding
receives the direct RMSNorm gradient `w_00 × G_0` plus key and value
contributions from all later receivers. Skip the query reduction at this
depth. Keep all queries unchanged until the sweep finishes.

At step `i`, one block owns all channels of a token. It reads the live
prefix twice, first to reconstruct X and then to compute the query
gradient. It gathers the key and value contributions from the current G
and every later G, then differentiates the key RMSNorm once. The FP8
input buffer becomes dY. Only after these reads can the kernel replace
`history[i]` with G and `rrms[i]` with its per-token scale
`max(abs(G)) / 127`. A zero row uses zero codes and scale.
Rounding G back to the FP8 grid of dX can erase the RMSNorm correction
and bias later score gradients. Scaled INT8 preserves more of that
correction with the same storage.

At width 2,048, up to 512 blocks accumulate FP32 partial query gradients
in 4 MiB of reusable scratch. A second kernel sums them in a fixed order
into the 64 × 2,048 FP32 query gradient table (512 KiB). No additional
history allocation is needed.

## Remaining work for Full AttnRes

Accumulate all contributions to a layer's `dY` before running its
output projection backward. Recompute the branch input and activations
from the [saved history and statistics](design.md#training-with-history-and-cached-statistics).

| Stage | Status and dependencies |
|---|---|
| FFN input gradient | **On hold** pending the output precision decision. Compute `dZ @ (W_f_i8 / 8) / sqrt(D)` and pass the result to input RMSNorm backward. |
| Attention output projection | **Pending.** Use attention `dY` with the recomputed INT8 attention output `A` for `dW_y`, and with INT8 `W_y` for `dA`. The existing FP8 × INT8 weight GEMM supports the first operation. |
| Learned attention heads | **Pending.** Propagate `dA` to Q, K and V. Account for sinks, per-head temperature, SSMax, the strict causal mask and per-head output RMSNorm. [Check weight quantization](#attention-backward-precision) before choosing the backward formats. |
| Fixed positional heads | **Pending.** Multiply by the receiving gate and route gradients to the selected V before differentiating its projection RMSNorm. For missing positions, sum gradients into the corresponding sink V. |
| Q, gate and KV projections | **Pending.** Compute gate weight and input gradients from the BF16 logits and the normalized heads. Backpropagate through learned K and positional V RMSNorm, preserve the V-only suffix of the packed KV rows, compute Q and KV weight gradients and sum all three input contributions. |
| Stack integration | **Partial.** After each branch produces dX, run the [AttnRes step](#full-attnres-backward) at the next lower depth. Finish with embedding gradients and update the queries after the sweep. |

The [runner](../src/main.rs) already saves Q and packed KV (Q and learned V ×8,
K and positional V ×16), BF16 gate logits, and two FP32 tensors. `attn_m[head, token]` stores the folded
offset for learned heads. `kv_rrms[token, head]` stores the multiplier
from raw INT32 projection to normalized code for each learned K (×16)
and positional V (×16). The latter is indexed by the **source** token.

Sink K and V are normalized before quantization. For each sink, reduce
gradients over tokens first, then differentiate RMSNorm once using the
FP32 master vector. After the optimizer update, normalize the new master
when writing its INT8 copy. The sink optimizer is still pending.

The older root-level `ffn_d_*.cu`, `attn_d_q.cuh` and `attn_d_kv.cuh`
are separate experiments outside this runner. Only the vocabulary head has
an optimizer, enabled with `--lion`. For each remaining projection, finish computing the
activation gradient with the old weights before overwriting them.

### Attention backward precision

The [attention kernel](../cuda/attn_fwd_i8.cuh) normalizes each learned
output before applying the gate and rounding to INT8. Let `H` be the
normalized head before gating, `z` the BF16 gate logit, and `G` the
gradient of the gated vector. For both learned and positional heads,
compute the gate gradient over channels and scale the value gradient.

```text
g  = sigmoid(z)
dz = dot(G, H) × g × (1 - g)
dH = g × G
```

Recompute logits in a separate GEMM alongside Q and reconstruct H for backward. Dividing a rounded
INT8 output by a nearly closed gate can erase most of the signal. For
positional heads, H comes from the selected V or fallback sink. For
learned heads, let `S` be the natural attention logits and `s = S × log2(e)`.
Ignoring rounding and the tiny effect of epsilon on the max shift, use

```text
G' = dH - H × mean(dH × H)
W  = exp2(s - attn_m)
dV = Wᵀ @ G'
dS = W × (G' @ Vᵀ)
```

The mean is over the head channels. Consider fusing this reduction into
the output projection's input-gradient epilogue. Include the sink in
`W` and apply the temperature and score scaling when propagating `dS`.
The RMS multiplier is already in `W`. Its rows need not sum to one and
its entries can exceed one. The vocabulary kernel still uses ordinary
log-sum-exp for cross-entropy.

Forward rounds real-token weights at ×255 against each tile's running
maximum. A final offset cannot recover that rounding exactly. Compare
reconstructed and replayed weights against autograd before choosing a
backward quantization scale. Check diffuse attention, nearly cancelling
values and the error in `G'` from reconstructing H. Account
for any per-query scale inside the reduction over queries in `dV`.

## Verification

Run the [AttnRes autograd check](../verify_attnres_bwd.py) with

```sh
python verify_attnres_bwd.py --create-inputs
cargo test --lib attnres_backward -- --ignored
python verify_attnres_bwd.py
```

It checks projected gradients, dY and dQ over complete reverse sweeps with
7 and 65 sources, including zero and nonzero queries. The 517-token case
also checks the uneven division of tokens among blocks.

From the repository root, run `python new_block.py --create-inputs` to
generate fresh inputs and references when needed. Run `cargo run` to
regenerate the kernels and write outputs to `tmp/block_rust/`, then
`./check.sh` to compare them with the references.

- The [projection check](../verify_output_projections.py) compares both E4M3
  outputs with PyTorch using the actual projection inputs from CUDA.
- The [GeGLU check](../verify_ffn_df.py) tests the factors and their application
  separately, then measures the combined error from both FP8 roundings.
- [Output weights](../verify_ffn_dw_y.py) and [input weights](../verify_ffn_dw_f.py)
  compare the full FP32 matrices with local PyTorch autograd using the
  same quantized operands as CUDA.
