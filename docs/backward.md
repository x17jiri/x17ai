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

## Remaining work for Full AttnRes

Accumulate all contributions to a layer's `dY` before running its
output projection backward. Recompute the branch input and activations
from the [saved history and statistics](design.md#training-with-history-and-cached-statistics).

| Stage | Status and dependencies |
|---|---|
| FFN input gradient | **On hold** pending the output precision decision. Compute `dZ @ (W_f_i8 / 8) / sqrt(D)` and pass the result to input RMSNorm backward. |
| Attention output projection | **Pending.** Use attention `dY` with the recomputed INT8 attention output `A` for `dW_y`, and with INT8 `W_y` for `dA`. The existing FP8 × INT8 weight GEMM supports the first operation. |
| Learned attention heads | **Pending.** Propagate `dA` to Q, K and V. Account for sinks, per-head temperature, SSMax, the strict causal mask and the 1.5 output scale. [Check probability quantization](#attention-backward-precision) before choosing the backward formats. |
| Fixed positional heads | **Pending.** Route each gradient to the V at the copied position or accumulate it into sink V when history is missing. These heads bypass Q, K, softmax and the 1.5 scale. |
| Q and KV projections | **Pending.** Backpropagate through per-head K RMSNorm, preserve the V-only suffix of the packed KV rows, compute both weight gradients and sum the two input contributions. |
| Input RMSNorm and Full AttnRes | **Pending.** Differentiate the normalized mixture, accumulate key and value contributions into every earlier source, and reduce the query gradient over tokens. Process the FFN and its AttnRes before the preceding attention layer. |

The [runner](../src/main.rs) already saves Q and packed KV (Q/V ×8,
K ×16), plus two FP32 tensors for the learned
heads. `attn_l[head, token]` stores the online softmax log-sum and
`k_rrms[token, head]` stores the multiplier from the raw projection
accumulator to the normalized K code.

The older root-level `ffn_d_*.cu`, `attn_d_q.cuh` and `attn_d_kv.cuh`
are separate experiments outside this runner. Only the vocabulary head has
an optimizer, enabled with `--lion`. For each remaining projection, finish computing the
activation gradient with the old weights before overwriting them.

### Attention backward precision

The [attention kernel](../cuda/attn_fwd_i8.cuh) includes `PROB_SCALE = 255`
in the unrounded softmax sum. For base-2 scores `s` after scaling and masking,
including the sink, reconstruct the FP32 probabilities per query and head as

```text
L = log2(255 * sum(exp2(s)))
P = 255 * exp2(s - L)
```

Check that each row sums to one before quantization. Forward rounds
`255 * exp2(s - running_max)` for the real-token product. Rounding normalized
`255 * P` in backward instead would zero every probability below `1/510`.
Even a whole row can vanish when attention is diffuse.

Before choosing a scale for `P` or the signed score gradient `dS`, compare
`dQ`, `dK` and `dV` with FP32 autograd on the same decoded inputs. Measure
lost probability mass and per-head gradient error on long contexts, repeated
tokens and nearly uniform attention. For `dV`, check whether to replay the
forward rounding or use reconstructed FP32 probabilities. A per-query scale
must be accounted for inside the reduction over queries in `Pᵀ @ dA`.

## Verification

From the repository root, run `python new_block.py --create-inputs` to
generate fresh inputs and references when needed. Run `cargo run` to
regenerate the kernels and write outputs to `tmp/block_rust/`, then
`./check.sh` to compare them with the references.

- The [projection check](../verify_output_projections.py) compares both INT8
  outputs with PyTorch using the actual projection inputs from CUDA.
- The [GeGLU check](../verify_ffn_df.py) tests the factors and their application
  separately, then measures the combined error from both FP8 roundings.
- [Output weights](../verify_ffn_dw_y.py) and [input weights](../verify_ffn_dw_f.py)
  compare the full FP32 matrices with local PyTorch autograd using the
  same quantized operands as CUDA.
