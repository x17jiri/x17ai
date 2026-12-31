# Backward kernel status

The [stack graph](../src/stack.rs) with `--lion` runs all 28 attention/FFN
pairs forward. Backward starts at the [vocabulary head](graphs/vocab_backward.png),
runs [FFN](graphs/ffn_backward.png) then [attention](graphs/attn_backward.png)
for pairs 27 through 0, then gathers the embedding gradient at depth one.
Lion updates the vocabulary matrix, both FFN projections, the attention
Q, gate, KV and output projections, the attention sinks, the learned
[head temperatures](#attention-query-and-temperature-gradients), the AttnRes
queries and the [active embedding rows](#sparse-embedding-update) in GPU memory.

Both branches rerun the original AttnRes forward kernel on the live
history prefix to reproduce their INT8 inputs exactly. AttnRes backward
still uses the saved folded offsets to compute gradients.

## Resident training buffers

The default 56-layer model uses 16,384 tokens, width 2,048 and vocabulary
size 16,384. The table counts shared allocations once. Projection and
vocabulary optimizer state includes INT16 remainders and BF16 momentum.
Embeddings, sinks, head temperatures and AttnRes queries have FP32 masters and BF16 momentum.

| GPU tensors | 56 layers (MiB) | 64 layers (MiB) |
|---|---:|---:|
| Parameters including both token tables | 838.05 | 948.63 |
| Lion for attention projections, sinks and temperatures | 1,750.64 | 2,000.73 |
| Lion for all FFN projections | 1,344.00 | 1,536.00 |
| Lion for vocabulary projection | 128.00 | 128.00 |
| Lion for input embeddings | 192.00 | 192.00 |
| Lion momentum for AttnRes queries | 0.22 | 0.25 |
| E4M3 history, reused for gradients | 1,824.00 | 2,080.00 |
| AttnRes and attention forward statistics | 224.06 | 256.06 |
| Shared scratch, token IDs, loss, hits and gradients | 480.91 | 480.98 |
| **Total** | **6,781.88** | **7,622.65** |

With the old 32K vocabulary and before adding query momentum,
`nvidia-smi` reported a peak of 7,031 MiB
used and 941 MiB free on an 8 GiB RTX 3060 Ti at 56 layers. At 64 layers
it reported 7,907 MiB used and 65 MiB free. The driver reserved about 220 MiB.
The default graph reuses scratch across pairs and keeps all 3,414.86 MiB
of optimizer state on the GPU. Temperature momentum adds 128 bytes per
attention layer, or 3.5 KiB across all 28 pairs.

## FFN projections

The graph recomputes the input projection and GeGLU with the factor
cache enabled. It skips the output projection during replay.
AttnRes consumes the FFN input gradient and produces the preceding attention
layer's output gradient.

The [standalone runner](../src/main.rs) tests the two branches with the
same input `X` and the same synthetic `d_y_bf16.safetensors` gradient.

### Implemented and checked

`T` is the token count, `D = MODEL_DIM` and `H = F_WIDTH`. FP8 means
E4M3. The projection weights and `X` use INT8 at ×8. Weight gradients
are with respect to the decoded weights.

| Kernel | Incoming gradient | Data from forward | Stored outputs |
|---|---|---|---|
| [`ffn_d_y_weights`](../cuda/gemm_b32.cuh) | `dY` BF16 | GeGLU output `F` FP8 | `dW_y` FP32 `[D, H]` |
| [`ffn_d_f`](../cuda/gemm_b16.cuh) | `dY` BF16 | `W_y` INT8 and `ffn_f_backvec` BF16 | `ffn_d_f_pregate` BF16 `[T, 2H]` |
| [`ffn_d_f_weights`](../cuda/gemm_b32.cuh) | `ffn_d_f_pregate` BF16 | `X` INT8 | `dW_f` FP32 `[2H, D]` |
| [`ffn_d_x`](../cuda/gemm_b32.cuh) | `ffn_d_f_pregate` BF16 | `W_f` INT8 | `dX` BF16 `[T, D]` |

```text
dY ──┬── ffn_d_y_weights ── dW_y
     └── ffn_d_f ── dZ
                    ├── ffn_d_f_weights ── dW_f
                    └── ffn_d_x ── dX ── AttnRes backward ── attention dY
```

`dZ` denotes `ffn_d_f_pregate`. The [GEMM template](../templates/basic_gemm/common.cuh)
uses BF16 operands and FP32 accumulation for all four backward GEMMs.
`GeGluBackwardWriter` keeps `dF` in registers and multiplies each value by
the two cached factors `[u × GELU′(g), GELU(g)]` to produce `dZ`. The
writer reads four BF16 pairs per lane directly from global memory. The
stack overwrites these factors with dZ in place. The standalone runner
keeps both for comparison with autograd. All three gradients carry their
full magnitude.

The two FP32 weight-gradient outputs in the table are available in the
standalone runner. The stack uses fused updates in this order.

```text
GeGLU replay → dF + GeGLU backward → dW_y + Lion → dX → dW_f + Lion → AttnRes backward
```

`dF` needs the old `W_y`. Its update must finish reading `dY` before `dX`
overwrites that buffer. The `W_f` update waits for `dX` to consume the old
weights. AttnRes reads BF16 dX and replaces it with attention dY.

Both weight gradients reduce across tokens. Their [gradient loader](../cuda/gemm_b16.cuh)
transposes BF16 tiles directly. Only the activation operand needs decoding.
The [FP32 and Lion writers](../cuda/gemm_b32.cuh) share the same even/odd
layout correction and projection scale. Each lane owns four consecutive
weights per store. The fused writer reads their INT8 codes and calls
[`Lion::update4`](../cuda/lion.cuh) with the FP32 gradients in registers.
It uses the same [split master weights](#fused-lion-update) as the vocabulary
kernel. The two FP32 gradient buffers would occupy 48 MiB. The persistent
INT16 remainders and BF16 momenta occupy 24 MiB each for this FFN.
See the [backward equations](design.md#ffn-output-weight-gradient) for details.

### FFN gradient precision experiment

The baseline at `ed4f45c` stores FFN gradients in E4M3 with per-token
scales. All variants used the same scaled E4M3 vocabulary dX and history from
the initialized 64-layer stack with zero AttnRes queries, the first
16,384 tokens of `data/train/0000.bin` and D = H = 2,048. Times are median
CUDA event measurements over 24 runs per variant in alternating order
after five warmups on an RTX 3060 Ti. The last column is the active path.

| Stage | E4M3 + scale, E4M3 factors | BF16, E4M3 factors | BF16, BF16 factors |
|---|---:|---:|---:|
| GeGLU replay | 3.01 ms | 3.01 ms | 3.13 ms |
| dF with GeGLU backward | 4.15 ms | 4.25 ms | 4.33 ms |
| dW_y with Lion | 4.70 ms | 4.37 ms | 4.37 ms |
| dX | 8.16 ms | 8.09 ms | 8.05 ms |
| dW_f with Lion | 9.82 ms | 8.27 ms | 8.27 ms |
| Four GEMMs | 26.89 ms | 24.96 ms | 25.08 ms |
| Graph segment | 72.20 ms | 70.75 ms | 71.06 ms |

The graph segment includes both adjacent AttnRes backward calls with
query reduction, replay of X and GeGLU, and the four GEMMs. Reusing the
dZ buffer for packed dKV limits the extra scratch to 4 MiB at these widths.

Relative L2 errors use FP32 products on the same stored inputs and
PyTorch autograd for the GeGLU derivatives. Holding the rounded E4M3
factors fixed instead isolates the gradient storage error in dX, which
falls from 4.09% to 0.29%.

| Gradient | E4M3 + scale, E4M3 factors | BF16, E4M3 factors | BF16, BF16 factors |
|---|---:|---:|---:|
| dY | 1.622% | 0.165% | 0.165% |
| dZ | 4.105% | 2.684% | 0.287% |
| dW_y | 1.381% | 0.127% | 0.127% |
| dX | 4.882% | 2.688% | 0.331% |
| dW_f | 3.437% | 2.210% | 0.236% |

A fourth variant preloaded BF16 factors into shared memory. This raised
dF time from 4.33 to 5.65 ms and graph time to 72.06 ms.
All variants produced identical E4M3 activations F.

## Attention output projection

The second AttnRes backward step in each pair rounds the gathered FP32 gradient directly
to BF16. Each token's magnitude is already included in `dY`.
The graph runs the following sequence for every attention layer.

```text
AttnRes → X → Q, gate and KV projections ─┐
dY (BF16) ─┬─ attn_d_a → dA (BF16) ───────┴─ attention replay
           │                                     ├─ G (BF16) → attn_dq and attn_dkv
           │                                     ├─ dz (BF16) in the tail of dQG
           │                                     └─ A (INT8 ×16)
           └─ attn_d_y_weights_lion ←───────────────┘
```

`attn_d_a` reads the original weights and writes BF16 `dA` into the 64 MiB
buffer shared with G. In parallel, the [graph](graphs/attn_backward.png)
reconstructs the attention input X and reruns the Q, gate and KV projections.
[Replay](../cuda/attn_fwd_i8.cuh) waits for all three projections and dA, then
repeats the running-max computation including U8 rounding. It leaves the
original folded offsets intact, differentiates the gate and learned-head
RMSNorm in registers, and regenerates the gated INT8 output. The stack
stores no pre-gate head tensor or pinned attention outputs.

Each replay lane owns the same channels of `dA` and `G`. It loads all its
channels before writing BF16 `G` in place. Both attention backward kernels
read `G` directly, so the sum over receivers for dK and dV includes each
receiver's own scale. The 64 MiB BF16 `dY` buffer previously held the
FFN gradients. Replay writes dz directly into the last 64 columns of
the BF16 input to the joint Q and gate backward GEMMs.

`attn_d_y_weights_lion` multiplies BF16 dY directly by the replayed A,
converting the INT8 codes to BF16 and applying the fixed scale in the
epilogue. It updates the weight codes, signed remainders and momentum
in place. The optimizer state takes 16 MiB for 2048 × 2048
weights. The standalone `attn_d_y_weights` writes FP32 gradients for
comparison. See the [projection equations](design.md#attention-output-projection-backward).

### BF16 gradient experiment

The comparison used the final attention layer of the initialized 64-layer
stack on the first 16,384 tokens of `data/train/0000.bin`, with zero AttnRes
queries and an unrestricted causal window. Both versions consumed the
same captured history, FFN gradient and forward tensors. These are median
CUDA event times over 24 alternating pairs after warmup on an RTX 3060 Ti.
The FP8 baseline is `f8b2f76`.

| Stage | E4M3 + scale | BF16 |
|---|---:|---:|
| AttnRes backward including query reduction | 18.61 ms | 18.63 ms |
| dA | 4.25 ms | 4.21 ms |
| Replay | 20.62 ms | 20.65 ms |
| Output dW with Lion | 5.15 ms | 4.19 ms |
| Four stages in series | 48.74 ms | 47.60 ms |
| Graph including concurrent dQ, dTemperature and dKV | 133.84 ms | 133.31 ms |

The reference gathered dY in FP32 from the same stored inputs and used FP32
projection products. Relative L2 error fell from 2.65% to 0.166% for dY,
3.75% to 0.235% for dA and 1.72% to 0.107% for dW. The fraction of dW
entries with a different sign fell from 0.624% to 0.038%. These numbers
isolate the local change. They exclude errors already in the FP8 history
and FFN gradient. See the [temperature results](../notes.md#attention-temperature-and-gradient-noise).

## Attention query and temperature gradients

The [dQ kernel](../cuda/attn_d_q_i8.cuh) runs after replay alongside the
output weight update. Each block processes two learned heads and 64 receivers.
Each warp holds 16 rows of Q, G and the FP32 accumulator R in registers.
It seeds R with the sink and streams double-buffered tiles of 16 KV rows
through 4 KiB of shared memory. The four positional heads have no Q.

Using decoded vectors, the [attention derivatives](#attention-backward-precision)
give the following expressions for head h and zero-based receiver t.

```text
n[t]    = t if window == 0 else min(t, window)
a[t]    = ln(n[t] + 4) / sqrt(HEAD_DIM)
S[t,j]  = a[t] × temperature[h] × dot(Q[t], K[j])
W[t,j]  = exp2(S[t,j] × log2(e) - saved_m[h,t])
R       = (W × (G @ Vᵀ)) @ K
dQ[t]   = temperature[h] × a[t] × R[t]
dTemperature[h] = sum_t(a[t] × dot(Q[t], R[t]))
```

The score product uses INT8 MMA. The kernel uses BF16 MMA for `G @ Vᵀ`
and FP16 MMA for `dS @ K`, both with FP32 accumulation. It leaves V and K
at ×8 and ×16 and folds both corrections into the epilogue.
There is no global score matrix. The epilogue computes the temperature
partial before rounding dQ, including when temperature is zero. One warp
per head [reduces the partials](../templates/attn/kernel.cu) in fixed order
and writes the FP32 gradient, including zeros for positional heads.

With `--lion`, the reduction waits for dQ and dKV to finish reading the
old temperatures. Lane zero updates each learned FP32 multiplier and its
BF16 momentum. Lion uses one tenth of the base step size (`1e-5`), the
same decay and the full gradient. Positional slots are untouched.
Sink reduction only needs dQ, so the Q and gate input gradient can still
overlap dKV. The KV input gradient waits for the temperature reduction
before the next pair can reuse the partials. Standalone dQ leaves the
temperatures unchanged. See the
[temperature monitoring plan](../notes.md#attention-temperature-and-gradient-noise).

With 16,384 tokens and 60 learned heads, decoded BF16 dQ takes 60 MiB.
The FP32 partials take 240 KiB and the 64 final gradients take 256 bytes.

## Sink gradients

The [query kernel](../cuda/attn_d_q_i8.cuh) already evaluates the sink
weight and score derivative before scanning real tokens. With decoded
operands, the per-receiver contributions are

```text
dV_sink += W_sink × G
dK_sink += W_sink × dot(G, V_sink) × a[t] × temperature[h] × Q[t]
```

The sink is the only source at token zero, so its score derivative is zero.
The kernel sums contributions across 16 receivers per warp, then across
four warps using 2 KiB of shared memory. One FP32 K/V pair per learned
head and 64 receivers takes 3.75 MiB in the default configuration, fitting
in the idle 4 MiB AttnRes query reduction buffer.

A [separate reduction](../cuda/attn_d_sinks.cuh) uses one warp per vector.
It sums the learned partials and reads the first `lag` rows of G directly
for positional V. Lags 0 through 3 require only six vectors in total.
The standalone output holds decoded FP32 gradients, all K followed by all V.
With Lion enabled the warp also differentiates RMSNorm once per FP32
master, updates the master and BF16 momentum, then normalizes the new
master for its INT8 copy. K and positional V use ×16 and learned V uses ×8.

## Packed KV projection gradient

The [dKV kernel](../cuda/attn_d_kv_i8.cuh) runs alongside dQ after replay.
A block owns 64 source tokens in one head. Its four warps share a double
buffer of 16 receiver rows of Q, G and saved offsets. Each warp holds 16
rows of K, V, dK and dV. For source s, only receivers t with `0 < t - s`
and, when enabled, `t - s <= window` contribute. Every output has a single
writer.

Using the decoded vectors and folded weights W from the query equations,
each tile contributes

```text
dV += Wᵀ @ G
dS  = W × (G @ Vᵀ)
dK += (dS × a[:, None] × temperature[h])ᵀ @ Q
```

Scores use INT8 MMA. The two products involving G use BF16 MMA, and
the dK product uses FP16 MMA. Both gradients accumulate in FP32.
Reconstructed W approximates the running-max U8 weights used for V
in forward. The full autograd check measures the effect of this difference.

For lag l, positional source s receives `G[s+l]` if that receiver exists
and zero otherwise. The first l receivers read sink values. Their
gradients belong to the separate sink parameters.

The epilogue differentiates RMSNorm for learned K and positional V.
For normalized code X at scale c, use `x = X / c` and compute
`r × (d - x × mean(x × d))`. The source's saved multiplier maps raw
integer dots to codes, so `r = kv_rrms × 8² × sqrt(MODEL_DIM) / c`.
The learned dK accumulator already carries the factor 8² from V and Q.
Learned V goes directly to the store.

The packed gradient mirrors the forward KV layout. It holds a K/V pair
per learned head followed by V alone for each positional head. At the default dimensions this
buffer takes 124 MiB (`16384 × 3968 × 2` bytes).

## Attention input projections

The [four projection GEMMs](design.md#attention-input-projection-backward)
consume BF16 `[dQ | dz]` and packed dKV at their original magnitude. They share the
FFN input projection kernels and use BF16 MMA with FP32 accumulation.
The 1920 Q channels and 64 gates form 1984 columns. Both the dX reduction
tile and the dW output row tile span 64 elements. The gate adds exactly
one tile to each GEMM. Separate Q and gate files load into contiguous
rows of one GPU allocation. The KV width stays 3968.

The [graph](../src/stack.rs) reuses the vocabulary input buffer for X once
the vocabulary update has finished reading it. AttnRes repeats the original
forward calculation at each depth so that the INT8 input matches forward exactly.
X stays live through both input weight updates. After the output update has
consumed dY and the sink reduction has finished, the Q and gate GEMM writes its
BF16 input gradient into the former dY buffer. The KV GEMM adds its result
there in the [epilogue](../cuda/gemm_b32.cuh), saving a 64 MiB intermediate
and a separate sum. Once both input weight updates finish, the preceding
pair consumes this dX in AttnRes backward.

Each weight GEMM uses the replayed X and waits for its own dX product to
finish reading the original weights. The joint Q and gate update can run alongside KV dX.
The graph fuses Lion into both reductions. Signed INT16 remainders and
BF16 momentum take 15.5 MiB for Q and gate and 31 MiB for KV. The standalone runner
exports FP32 weight gradients and both stages of the BF16 dX sum.

### Cost of the in-place addition and sink gradients

At 16,384 tokens, alternating the same KV dX GEMM with and without the
BF16 read in the epilogue isolates the cost of the 64 MiB input. The table
shows median CUDA event times. The sink comparison includes the separate
temperature reduction in both runs and excludes the sink optimizer.

| Kernel | Before | After | Alternating pairs |
|---|---:|---:|---:|
| KV dX, plain store vs in-place addition | 8.227 ms | 8.430 ms | 48 |
| dQ and dTemperature, adding sink gradients | 34.278 ms | 34.255 ms | 20 |

The median paired KV overhead was 0.202 ms (2.45%). The change for dQ was
within timing noise. The original and extended kernels produced identical
BF16 dQ values.

## Vocabulary input gradient

The [Rust graph](../src/vocab.rs) launches the [vocabulary kernel](../cuda/vocab_fwd_dx.cuh)
after the final AttnRes. The kernel computes the summed-loss gradient
`dX = (P @ W - W[target]) / sqrt(D)` with running-maximum U8 rounding
for the weighted sum. It subtracts the target in accumulator units, so a
fully saturated correct prediction can cancel exactly. It divides by the
softmax denominator and the U8 scale of 255, applies `1 / (8 * sqrt(D))`,
and rounds once to BF16. Loss and log-sum-exp remain FP32.

On the first 16,384 tokens of `data/train/0000.bin`, changing this store
from scaled E4M3 to BF16 reduced relative RMS error against FP32 autograd
from 2.425% to 0.167%. The running-maximum U8 arithmetic was unchanged.
Across 24 alternating pairs on an RTX 3060 Ti, median forward + dX time
went from 143.74 to 142.89 ms. Loss and log-sum-exp matched bit for bit.
Sharing the gradient buffer across branches and reusing attention dA
for F saved 32 MiB of training scratch plus the 64 KiB scale vector.

### Gradient storage

Only the projected AttnRes gradients G stored in history use per-token
RMS scaling. Each row uses one E4M3 byte per channel and an FP32 multiplier.
For a nonzero gradient row `v`, the target RMS before rounding is 8.

```text
scale = sqrt(mean(v²)) / 8
codes = E4M3(v / scale)
decoded = float(codes) × scale
```

A zero row uses zero codes and scale. At width 2,048 even a row with
all its energy in one channel has peak magnitude at most
`8 × sqrt(2048) ≈ 362` before rounding, below the E4M3 limit of 448.
Very small components can still round to zero. Restoring the multiplier
before summing preserves relative gradient magnitudes across tokens and
layers up to quantization error.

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
the next tile. The reference path writes FP32 `[16384, 2048]` (128 MiB).
The dW kernel uses L and never reads dX.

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
call. The [stack graph](../src/stack.rs) runs depths 57 down to 1 with `--lion`.
The vocabulary head supplies BF16 `dX[56]`. The first step produces BF16
`dY[56]` for the final FFN and FP32 `dQ[55]` for the vocabulary query.
The FFN supplies BF16 `dX[55]` for the second step, which produces `dQ[54]`
and gathers BF16 `dY[55]` for the last attention layer from both receivers.
The isolated test supplies independent upstream gradients at every depth.

Number sources from the embedding at 0 to the final FFN at 56. Receiver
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
gradient. It expands dX to FP32 before the projection and uses the FP32 G for
the current step. For each later receiver it folds the stored G scale
into `w_ji` in both the value and key terms. It gathers in FP32 and
differentiates the key RMSNorm once.

| Destination | Before step i | After step i |
|---|---|---|
| `history[i]` | Forward source Y | Projected gradient G needed by earlier layers |
| `rrms[i]` | Key multiplier | G decode scale |
| `head.grad` | BF16 dX | BF16 dY |

A CTA owns an entire token, so dY replaces BF16 dX in place at every
depth, including the vocabulary boundary. G always uses
[RMS 8 storage](#gradient-storage). Rounding G to FP8 can erase the small
correction along X and bias later score gradients. Before
packing G, the kernel rounds in registers and subtracts the component
of the rounding error along X. It repeats this once to correct the
remaining error. The current FP32 query and source gradients stay unchanged.

At width 2,048, up to 512 blocks accumulate FP32 partial query gradients
in 4 MiB of reusable scratch. A second kernel sums them in a fixed order
into the 56 × 2,048 FP32 query gradient table (448 KiB). No additional
history allocation is needed.

### AttnRes query update

The [query update](../templates/attnres/kernel.cu) waits for depth-one
AttnRes backward. It applies [Lion](../cuda/lion.cuh) to the entire
FP32 table in one launch and leaves dQ available for inspection. Each thread
updates one query component and its BF16 momentum. All 56 rows together
need 224 KiB of momentum. The base learning rate and decay match the
projection updates.

Updating a query during its reduction would change the key gradients
of earlier sources, which still read that query. The embedding is the
last source that needs the original queries.

### Sparse embedding update

After both input weight updates in pair 0, AttnRes backward replaces
the first attention layer's BF16 dX with BF16 `dY[0]` in the same buffer.
It includes the direct RMSNorm path and every later receiver's key and
value contributions. The [embedding kernel](../cuda/embedding.cu) can now
run alongside the query update.

For each input ID `v`, sum `dY[0,t]` over all positions `t` where
`ids[t] == v`. Use the unshifted IDs from lookup, including ID 0.
Each block covers one position and 2,048 channels. Each warp scans the
ID vector in groups of 32. If it finds an earlier occurrence of its ID
it exits. The first occurrence accumulates all matching BF16 gradients
in token order in FP32 registers. This avoids atomics, sorting and a
separate embedding gradient table.

If the ID occurs, apply one Lion step to the sum, even when it is zero.
Write the updated FP32 master, BF16 momentum and E4M3 lookup codes together.
Absent rows skip the entire step, including both momentum and weight decay.
At 16,384 IDs the master takes 128 MiB and momentum takes 64 MiB.

On the RTX 3060 Ti, the first 16,384 training positions contain 3,725
distinct IDs. The sparse update alone took 1.31 ms (median of 25 graph
launches), down from 3.93 ms when every vocabulary row scanned the full
sequence. This excludes the depth-one AttnRes call. The number of ID
comparisons can still grow quadratically for sequences of distinct IDs.

## Remaining work for Full AttnRes

Prefer folding uniform factors into an existing scale. When a factor
would cost a separate operation, check whether a following RMSNorm
cancels it or a fixed rescaling of the entire gradient leaves the
optimizer update unchanged. Preserve relative scales when summing
tokens or branches. Normalizing FP8 codes and saving a decode scale
preserves the original magnitude, so that operation alone does not
cancel a factor.

The [stack window schedule](design.md#sliding-windows) applies to forward,
replay, dQ and dK/dV. The single-pair benchmark keeps full causal attention.
Set `ATTENTION_WINDOWS` to `[0]` in the model configuration for the same
baseline across the whole stack.

The [runner](../src/main.rs) already saves Q and packed KV (Q and learned V ×8,
K and positional V ×16), BF16 gate logits, and two FP32 tensors. `attn_m[head, token]` stores the folded
offset for learned heads. `kv_rrms[token, head]` stores the multiplier
from raw INT32 projection to normalized code for each learned K (×16)
and positional V (×16). The latter is indexed by the **source** token.

The older root-level `ffn_d_*.cu`, `attn_d_q.cuh` and `attn_d_kv.cuh`
are separate experiments outside this runner.

### Attention backward precision

Let `H` be the normalized head before gating, `z` the BF16 logit,
and `dA` the decoded gradient of the gated vector. [Replay](../cuda/attn_fwd_i8.cuh)
computes a dot product over channels and stores both gradients per receiver.

```text
g  = sigmoid(z)
d  = dot(dA, H)
dz = d × g × (1 - g)
G  = g × (dA - H × d / HEAD_DIM)    learned heads
G  = g × dA                         positional heads
```

Positional heads use the selected V or its fallback sink as H. Their
RMSNorm belongs to the source KV projection. For learned heads, let
`S` be the natural attention logits and `s = S × log2(e)`. Ignoring
rounding and the tiny effect of epsilon on the max shift, the remaining
attention derivatives are

```text
W  = exp2(s - attn_m)
dV = Wᵀ @ G
dS = W × (G @ Vᵀ)
```

Include the sink in `W` and apply temperature and score scaling when
propagating `dS`. The RMS multiplier is already in `W`. Its rows need
not sum to one and its entries can exceed one. The vocabulary kernel
still uses ordinary log-sum-exp for cross-entropy.

Forward rounds real-token weights at ×255 against each tile's running
maximum. A final offset cannot recover that rounding exactly. Compare
reconstructed and replayed weights against autograd before choosing a
backward quantization scale. Check diffuse attention, nearly cancelling
values and gradients of the per-head temperature. Use the stored BF16 G
directly in these formulas. AttnRes already applied the receiver scale.

## Verification

Run the [AttnRes autograd check](../verify_attnres_bwd.py) with

```sh
python verify_attnres_bwd.py --create-inputs
cargo test --lib attnres_backward -- --ignored
python verify_attnres_bwd.py
```

It checks projected gradients, dY and dQ over complete reverse sweeps with
7 and 65 sources, including zero and nonzero queries. It checks zero rows,
RMS 8 storage and independent per-token scales with upstream magnitudes
ranging from 2⁻¹² to 2¹⁰. Two identical token histories with a 2²² ratio
between their upstream gradients must give identical G codes and preserve
that ratio in the G scale and BF16 dY. Every receiver replaces BF16
dX in place. The 517-token
case also checks the uneven division of tokens among blocks.

From the repository root, run `python new_block.py --create-inputs` to
generate fresh inputs and references when needed. Run `cargo run` to
regenerate the kernels and write outputs to `tmp/block_rust/`, then
`./check.sh` to compare them with the references.

- The [projection check](../verify_output_projections.py) compares both E4M3
  outputs with PyTorch using the actual projection inputs from CUDA.
- The [attention projection backward check](../verify_attn_y_bwd.py) compares
  BF16 `dA` and the FP32 weight gradient with PyTorch autograd.
- The [replay check](../verify_attn_replay.py) requires a byte-identical
  regenerated A and compares learned and positional G and dz against local
  autograd using the PyTorch pre-gate head values.
- The [query check](../verify_attn_dq.py) differentiates the online U8 forward
  with straight-through rounding on sampled rows and checks the temperature
  reduction using `temperature × dTemperature = sum(Q × dQ)`. Run
  `python verify_attn_dq.py --full` for autograd on every token and the
  number of learned heads whose temperature gradient changes sign. A second
  reference starts from the stored BF16 G to isolate the query kernel's error.
  The check also differentiates the sink term for every token and verifies
  the positional V prefix sums.
- The [KV check](../verify_attn_dkv.py) samples learned sources across all heads
  and checks every positional source. Run `python verify_attn_dkv.py --full`
  to differentiate the online U8 forward for every source and receiver,
  including the gate and the unquantized projection RMSNorm.
- The [Q, gate and KV projection check](../verify_attn_qkv_bwd.py) uses the stored
  BF16 dQG and dKV to check all three FP32 weight gradients, Q and gate dX, the in-place
  KV addition and the combined BF16 dX against PyTorch autograd.
- The [GeGLU check](../verify_ffn_df.py) tests the factors and their application
  separately, then includes the BF16 rounding of the factors in the comparison.
- [Output weights](../verify_ffn_dw_y.py) and [input weights](../verify_ffn_dw_f.py)
  compare the full FP32 matrices with local PyTorch autograd using the
  same BF16 gradients and decoded activation operands.
- The [input gradient check](../verify_ffn_dx.py) compares BF16 dX with
  FP32 autograd using the stored BF16 dZ.
- `cargo test --bin x17ai attention_replay_across_pairs -- --ignored` runs the
  first two pairs with windows of 128 and 256. It checks that backward recovers
  the first attention output exactly after the second pair overwrote Q, KV
  and gate logits, and that both pairs produce query gradients. It also checks
  that the first 129 outputs match unrestricted attention and later outputs differ.
- `cargo test --bin x17ai sparse_embedding_lion -- --ignored` checks
  the two-step embedding update against a CPU reference, including repeated
  IDs, exact cancellation and changed IDs on graph replay.
- `cargo test --bin x17ai lion_all_pairs -- --ignored --nocapture` runs two complete
  sweeps, samples projection and sink momentum in every pair, and checks
  every AttnRes query and momentum against a CPU Lion step using the
  corresponding FP32 dQ on each launch. It checks the temperatures and
  momentum of every learned head against CPU Lion at one tenth of the
  base rate and verifies that positional slots stay fixed. It also checks the most frequent
  input ID against a CPU sum of its BF16 gradients and times the sparse update.
- `cargo test --bin x17ai vocab_fixture -- --ignored` runs the stack twice
  with only the final pair enabled for backward so its scratch stays live.
  It checks the second Lion step for all six projection matrices of the
  final pair against the unfused FP32 gradients. It verifies sink masters,
  momentum and re-encoded INT8 sinks against a CPU reference, checks
  the regenerated `A`, reproduces `dA` with the old weights and compares
  G, dQG, dKV, dTemperature, sink gradients and full dX with direct launches. It also
  checks both replayed INT8 inputs byte for byte, sampled projection gradients
  against the actual inputs and BF16 gradients, both query gradients,
  both retired history slots and the last attention dY.
