# Transformer design

The [stack launcher](../src/stack.rs) runs the [Full AttnRes stack](#stack-with-full-attention-residuals)
as a CUDA graph with `cargo run -- --model model`. Plain `cargo run` tests
the two branches independently with the same X.

## Current forward kernels

The seven kernels use INT8 projection weights at ×8. Q and K use different
scales to limit INT8 overflow. FP8 uses the E4M3 format.

```text
X (INT8 ×8)
│
├── attn_q_fwd    Q projection ─── Q (INT8 ×8) ───────────────┐
├── attn_gate_fwd Gate projection ─ Gate logits (BF16) ───────┤
├── attn_kv_fwd   KV projection ┬─ K RMSNorm ─ K (INT8 ×16) ──┤
│                               ├─ Learned V (INT8 ×8) ───────┤
│                               └─ Pos V RMSNorm (INT8 ×16) ──┤
│                                                             │
│   attn_fwd_i8   Attention (60 learned + 4 fixed heads) ◄────┘
│                 └── Per-head RMSNorm → sigmoid gate → A (INT8 ×16)
│                     │
│   attn_y_fwd        └── Output projection → Y_attn (FP8 E4M3)
│
└── ffn_f_fwd     FFN projection + GeGLU
                  └── F (FP8)
                      │
    ffn_y_fwd_f8      └── Output projection → Y_ffn (FP8 E4M3)
```

GeGLU multiplies the gate activation and the linear branch. E4M3
accommodates the resulting tails and resolves small values near zero.
Both output projections write unnormalized E4M3 values to history.
This retains precision near zero when a projection has small outputs.

Both output weight matrices have `MODEL_DIM` rows. The attention projection
uses INT8 MMA with INT32 accumulation. The FFN projection unpacks pairs
of F and weight codes into FP16 and accumulates in FP32. Moving E4M3
bits into FP16 without adjusting the exponent bias gives F / 256, so
the epilogue multiplies its scale by 256. With A and W expressed as
integer codes and F decoded, the projections compute

```text
Y_attn = E4M3(A @ W_attnᵀ / (16 × 8 × sqrt(ATTN_WIDTH)))
Y_ffn  = E4M3(F @ W_ffnᵀ × GELU_VAR_FIX / (8 × sqrt(F_WIDTH)))
```

The KV projection writes FP32 multipliers for learned K and positional V.
Attention saves one FP32 [folded offset](#learned-head-output-rmsnorm)
per learned head and token.
The runner also saves the GeGLU factors for the
[FFN backward checks](backward.md). Both standalone projection checks
use the same deterministic FP8 `dY` fixture with per-token FP32 scales.
The stack computes separate FFN and attention gradients with
[AttnRes backward](backward.md#full-attnres-backward).

### Attention output projection backward

Let `dY_fp8` be the E4M3 values of the incoming gradient, `s` its per-token
decode multiplier, and `A` and `W_y` the stored INT8 codes.

```text
attn_d_a          dA_fp8 = E4M3(dY_fp8 @ W_y / (8 × sqrt(ATTN_WIDTH)))
                  dA     = s × dA_fp8
attn_d_y_weights  dW_y   = BF16(s × dY_fp8)ᵀ @ A / (16 × sqrt(ATTN_WIDTH))
```

`dA` is the gradient of the gated, normalized head outputs. Its GEMM
reduces over channels, so the token scale stays outside the product.
`dW_y` reduces over tokens and applies the scale in the gradient loader.
Both GEMMs accumulate in FP32. Between them the graph replays attention
to regenerate A and differentiate the gate and output RMSNorm. The weight
GEMM updates the decoded weights with [Lion](backward.md#fused-lion-update).

### FFN output weight gradient

`ffn_d_y_weights` computes the gradient of the decoded output projection
weights from the incoming gradient `dY` and the GeGLU output `F`.

```text
dY[t] = BF16(dY_fp8[t] * grad_scale[t])
dW_y  = (GELU_VAR_FIX / sqrt(F_WIDTH)) * dYᵀ F

dY_fp8      [tokens, MODEL_DIM]    FP8 E4M3
grad_scale  [tokens]               FP32
F           [tokens, F_WIDTH]      FP8 E4M3
dW_y        [MODEL_DIM, F_WIDTH]   FP32
```

Both loaders transpose FP8 tiles as they read shared memory. The gradient
loader multiplies the decoded values by the token scales in FP32 before
rounding them to BF16. Two buffers of 64 scales take 512 bytes of shared
memory. The writer applies the constant projection scale after FP32
accumulation and restores the original weight layout.

`verify_ffn_dw_y.py` differentiates the PyTorch projection with the same
saved F and incoming dY. This isolates the GEMM from earlier quantization
errors. The check compares all entries and the relative RMS error.

### FFN activation gradient and GeGLU backward

For each pair of scaled inputs `[g, u]`, `ffn_f_fwd` computes
`F = GELU(g) * u`. During replay it also saves the two local derivatives
in FP8 E4M3.
The `ffn_d_f` kernel reads the original INT8 output weights and applies
these derivatives in the epilogue of the output projection backward.

```text
ffn_f_backvec    = [u * GELU′(g), GELU(g)]
dF               = (GELU_VAR_FIX / sqrt(F_WIDTH)) * dY_fp8 @ (W_y_i8 / 8)
ffn_d_f_pregate  = E4M3(0.5 * [dF * u * GELU′(g), dF * GELU(g)])
```

`dF` stays in FP32 registers. The epilogue writes interleaved FP8
`[dg, du]` pairs in the column order needed by the input projection's
`dX` and `dW_f` matmuls. Both the cache and the gradient have shape
`[tokens, 2 * F_WIDTH]`. At 16,384 tokens and width 2,048 each occupies
64 MiB. The stack preloads each tile of factors before overwriting it
with the gradient. The writer folds `FFN_DZ_SCALE = 0.5` into the
projection constant to give the GeGLU products twice the headroom.
The per-token scale buffer stays unchanged. Decode the stored gradient
with `2 * grad_scale[t]`. The smallest components can now round to zero.

`verify_ffn_df.py` checks the saved factors against PyTorch autograd,
then checks the gradient using the stored factors. It also measures the
combined error of both FP8 roundings against autograd with the same `dY`.

### FFN input weight gradient

`ffn_d_f_weights` uses the interleaved GeGLU gradients and the original
quantized input to differentiate the first projection.

```text
Z_mma[t] = BF16(ffn_d_f_pregate[t] * grad_scale[t])
dW_f     = Z_mmaᵀ @ X_i8 * (2 / (8 * sqrt(MODEL_DIM)))

ffn_d_f_pregate  [tokens, 2 * F_WIDTH]     FP8 E4M3
X_i8             [tokens, MODEL_DIM]       INT8 ×8
dW_f             [2 * F_WIDTH, MODEL_DIM]  FP32
```

Both weight gradients use the same tiled transpose and FP32 accumulation.
For `dW_f`, the second loader expands signed INT8 bytes to BF16. The
writer folds the inverse storage factor into the input scale after
accumulation. Each pair of
output rows corresponds to the gate and linear weights of one feature.

`verify_ffn_dw_f.py` compares the entire matrix with PyTorch autograd
using the same decoded X and saved FP8 preactivation gradients.

### FFN input gradient

`ffn_d_x` and `ffn_d_f` share a [packed BF16 decoder](../cuda/gemm_b16.cuh).
It takes two adjacent E4M3 gradient codes, aligns their sign and magnitude
bits, then restores the exponent bias in both lanes with a single
`fma.rn.bf16x2` using 2¹²⁰. The weight-gradient kernels use the same
decoder on pairs from two tokens after transposing the tile.

The transposed INT8 weight load gives each lane columns in order 0, 2, 1, 3.
`E4m3EvenOddStore` repacks these in order 0, 1, 2, 3 for the FP8 store.

```text
dX_fp8 = E4M3((ffn_d_f_pregate @ W_f_i8) * (2 / (8 * sqrt(MODEL_DIM))))
dX[t]  = dX_fp8[t] * grad_scale[t]
```

The reduction runs over features, so the token multiplier can stay in
the original scale buffer. The output reuses the `dY` buffer. Its RMS
can differ from 8 and it has no fixed bound of 448 before rounding.
The next AttnRes step decodes `dX` and chooses fresh scales for G and dY.
[`verify_ffn_dx.py`](../verify_ffn_dx.py) checks the stored codes and
decoded gradient against PyTorch autograd.

### FFN Lion updates

The standalone runner stores both gradients in FP32 for verification.
With `--lion`, the stack uses [`b32::LionMatrixWriter`](../cuda/gemm_b32.cuh)
for both weight gradients. Each thread reduces over all tokens for its
weights, then updates the INT8 codes, signed INT16 remainders and BF16
momenta in place. The update uses the [vocabulary Lion equations](backward.md#fused-lion-update).
Each input gradient must read the pre-update weights, so the graph runs
`dF → update W_y → dX → update W_f`. The two updates share the original
token scales and leave the scale buffer intact until AttnRes consumes dX.

## Stack with Full Attention Residuals

Use [Full Attention Residuals](https://arxiv.org/pdf/2603.15031#page=4)
before each attention and FFN layer. Each output projection
produces `MODEL_DIM` channels. Append each result to the history
before computing the next layer's input.

```text
history[0] (FP8 E4M3) ← token lookup (u16 IDs) or direct E4M3 upload
  │
  ├─ AttnRes (skip mixing at depth one) → RMSNorm → X_attn (INT8)
  │    → Q, gate and KV projections → gated attention → output projection
  │    → append Y_attn (FP8 E4M3) to history
  │
  └─ AttnRes(q_ffn)  → RMSNorm → X_ffn (INT8)
       → input projection + GeGLU (FP8) → output projection
       → append Y_ffn (FP8 E4M3) to history
```

The first attention layer just normalizes the embedding. For each token
at later depths, score every earlier output and the embedding with the
receiving layer's learned query. Apply RMSNorm to the keys and use the
original vectors as values. A second RMSNorm acts on the weighted sum
before quantization. Initialize the queries to zero for uniform weights
as in [Section 5](https://arxiv.org/pdf/2603.15031#page=8). E4M3 history
and INT8 layer inputs are project choices. Validate their scales across depth.

Store the FP32 queries in execution order in `model/attnres/attnres_q.safetensors`.
Depth one has no query. Starting at depth two, forward and replay use
row `depth - 2`. Row 0 feeds the first FFN. Row 63 mixes the embedding
and all 64 layer outputs for the [vocabulary head](../src/vocab.rs).
This final mixture reuses the X
workspace and needs no additional history slot.

```text
History[0..64] → final AttnRes + RMSNorm → X_vocab (INT8 ×8)
  X_vocab, W_vocab (INT8 ×8), next-token IDs (u16)
    └─ forward_dx → loss (FP32 nats), L (FP32 base 2), dX (E4M3 + FP32 scale)
         ├─ optional AttnRes backward → final FFN dY (E4M3 + FP32 scale), dQ[63] (FP32)
         │    └─ FFN replay and backward → update W_y and W_f, dX (E4M3 + same scale)
         │         └─ AttnRes backward → last attention dY (E4M3 + FP32 scale), dQ[62] (FP32)
         │              └─ Attention projection backward → dA (E4M3 + same scale)
         │                   └─ Attention replay → A (INT8 ×16), G (BF16), dz (FP32)
         │                        ├─ A and dY → update attention W_y
         │                        ├─ G, Q, KV and offsets → dQ (BF16), dTemperature (FP32)
         │                        └─ G, Q, KV, offsets and kv_rrms → packed dKV (BF16)
         └─ optional backward_lion using X_vocab, W_vocab, targets and L
              → overwrite W_vocab, INT16 remainder and BF16 momentum
```

History slot 0 holds the whole `[tokens, MODEL_DIM]` embedding matrix.
For token IDs, the [embedding kernel](../cuda/embedding_fwd_f8.cu)
copies rows from the independent E4M3 table, 16 bytes per thread.
For precomputed E4M3 embeddings, a single graph upload writes directly
to slot 0. The first AttnRes call computes the embedding RRMS and writes
the normalized INT8 ×8 input to the projection kernels.

Each output projection
precedes the next AttnRes node, so the history prefix is complete before
the next layer reuses X and scratch space. The Q, gate and KV projections
all depend on the same AttnRes node and write separate buffers. They can
overlap, and attention waits for all three.
After each attention output projection reads A, the next layer is free
to overwrite that workspace. Only the diagnostic tests request attention
downloads. The normal graph downloads the final FFN output and, when
the vocabulary head runs, the per-token loss.

### Single-query forward

Use [variant A](../cuda/attnres_fwd_i8.cuh) with one 128-thread block
per token and an FP32 query. At width 2,048 each thread holds 16 query
elements and 16 FP32 accumulators. The block scans the active history
once, tracks the running score maximum and weighted sum, and fuses the
final RMSNorm and INT8 ×8 store.
The [Rust launcher](../src/device/cuda/attnres.rs) accepts a history depth
so layers can reuse the same allocation. Append one history entry before
each call. Starting at depth one, the kernel fills the FP32 `rrms` cache
incrementally. Earlier rows must use the same epsilon.

At depth `h`, each token reads cached values for entries 0 through
`h - 2`. For entry `h - 1` it sums squares of the decoded E4M3
values in FP32. The cached multiplier folds in the base-2 conversion,
so each FP32 query uses `score = dot(query, Y) × rrms`, where
`rrms = rsqrt(mean(Y²) / log2(e)² + eps)`. At depth one this
initializes the embedding row without reading the cache. Forward, replay
and backward all use `rrms[0, token] / log2(e)` to normalize the embedding.
Reusing this multiplier gives the embedding RMSNorm an effective epsilon of
`eps × log2(e)²`. Depth one skips the query, softmax and folded offset. An output
appended after the final AttnRes call has no cached multiplier until
another call consumes it.

### Folded offset for replay

Starting at depth two, forward stores one FP32 value per query and token in
`saved_m[depth - 2, token]`. Row 0 belongs to the first FFN and row 63 to
the vocabulary head in the 64-layer stack. With base-2 scores, running maximum `m`
and decoded E4M3 history values `Y_i`, compute

```text
A       = sum(exp2(score_i - m) × Y_i)
scale   = rsqrt(mean(A²) + eps)
saved_m = m - log2(scale)
w_i     = exp2(score_i - saved_m)
X_code  = round_clamp(8 × sum(w_i × Y_i))
```

RMS normalization cancels the common softmax denominator. The kernel
adds epsilon to guard against a zero sum. Only the final store applies
the INT8 scale of eight.

At depths two and above, replay reads all source RRMS values and the saved offset, skips the running
maximum and final RMS reduction, and rounds X to INT8. The different FP32
operation order can change rounding near a quantization boundary.
Backward can recover softmax probabilities by dividing the folded weights
by their sum when needed.

### Training with history and cached statistics

Keep the embedding and layer outputs in E4M3 history, plus their per-token
FP32 score multipliers. At 16,384 tokens and width 2,048, 64 layers plus the
embedding take 2,080 MiB of codes and about 4 MiB of source statistics.
The 64 rows of folded offsets use another 4 MiB. Reuse
one workspace across layers for the normalized input and branch tensors.

| Forward kernel | Initial pass | Recompute before backward |
|---|---|---|
| AttnRes | Cache newest history RRMS and save a folded offset at depths ≥ 2 | Replay X using the cached statistics |
| Q and gate projections | Write Q and BF16 gate logits to scratch | Recompute both from X |
| KV projection | Write KV and keep K and positional V multipliers | Reconstruct KV |
| Attention | Keep folded offsets, reuse A after the output projection | Replay A and compute G and dz in the epilogue |
| FFN input projection | Write F, omit `backvec` | Also save both GeGLU factors |
| Output projection | Append Y to history | Skip this projection |

The 32 attention layers share one 32 MiB INT8 output buffer at 16,384
tokens and width 2,048. The last layer retains Q, packed KV and gate
logits in scratch through the FFN backward pass. Earlier layers will
need to recompute them from their AttnRes inputs.

Attention replay repeats the original INT8 attention scan with the
same running maxima, U8 rounding and sink contributions. The epilogue
uses the FP32 normalized head in registers for [gate and RMSNorm
backward](backward.md#attention-backward-precision). It regenerates A
with the forward rounding path and leaves the original folded offsets
unchanged. Positional heads read V from the appropriate lag or sink.
Replay applies the per-token scale of dA before storing G and dz.
At the default dimensions BF16 G reuses the GeGLU factor workspace and
FP32 dz reuses the AttnRes query reduction workspace. The [attention
query kernel](backward.md#attention-query-and-temperature-gradients) reads
G directly. It writes 60 MiB of BF16 query
gradients and reduces 240 KiB of temperature partials to 64 FP32 values.
The [KV gradient kernel](backward.md#packed-kv-projection-gradient) writes
124 MiB of BF16 in the forward KV layout. It differentiates the projection
RMSNorm for learned K and positional V before the store. Both dQ and dKV
include the receiver scale and can feed the projection GEMMs directly.

The linear output projection backward
needs its input, original weights and incoming gradient. It can skip
reconstructing Y. Finish the branch and its AttnRes backward before
reusing the workspace. [AttnRes backward](backward.md#full-attnres-backward)
replaces each retired history slot with G in E4M3 at RMS 8. Its cached
key multiplier becomes the FP32 decode scale. The gathered dY reuses
the dX workspace and has its own per-token scale. Earlier layers can
still read G and replay the live history prefix.

The stack currently replays the final FFN and the last attention scan. With the standard test
inputs, `cargo test --bin x17ai history_only_forward -- --ignored` compares
KV, A and F byte for byte with and without the optional writes. It also
checks that overwriting the factors produces exactly the same preactivation
gradient as using a separate output buffer.

### Optional two-phase scheduling

[Appendix B](https://arxiv.org/pdf/2603.15031#page=21) groups consecutive
layers for inference. Every layer output remains individually addressable.
For a group of `S` layers, all `S` query vectors are known in advance.

1. Read the history preceding the group once per token and evaluate all
   `S` queries together. Save one partial softmax result per query.
2. Run the layers in order. For each query, merge its partial result with
   contributions from earlier layers in the same group using online softmax.

For `L` layers, the paper estimates amortized traffic of
`(S + L/S) × MODEL_DIM` elements per token per layer. Start near
`S = sqrt(L)` and benchmark the workspace and register cost on our GPU.
This schedule preserves the full set of scores and quadratic arithmetic.

Both schedules can reuse the same E4M3 vector for key and value with
one cached score multiplier per token and history entry. Keep partial
sums in FP32. For base-2 scores `s_i` and decoded history values `Y_i`, track

```text
m = max(s_i)
A = sum(exp2(s_i - m) * Y_i)
```

When merging, rescale each partial `A` to the new maximum before adding.
Apply the same RMS normalization and INT8 rounding as in the single-query
kernel after the final merge.

## INT8 attention

Forward and replay process two heads and 64 query tokens per block.
Each pair of 32-channel heads fills one 128-byte KV row. The double
buffer for 16 KV rows per step takes 4 KiB. Each Q row copies 64 bytes
into a 128-byte shared-memory row for the swizzled load, bringing total
shared memory to 12 KiB per block.

Each learned head holds 32 K codes at ×16 followed by 32 V codes at ×8.
Per-head RMSNorm bounds each K and A component by √32, so ×16 fits in signed
INT8 and halves the rounding step. Sink keys use the same scale as K.
Q, learned sink V and the projection weights stay at ×8. Attention divides the
integer Q·K scores by 128 as part of temperature scaling. Both sink
tables are RMS-normalized per head before INT8 conversion. This
[constrains the magnitude of learned sink V](../notes.md#sink-v-magnitude-and-training).

### Per-head output gates

Each token controls all 64 heads with one sigmoid per head. The
[layer graph](../src/layers.rs) projects X into 1,920 query channels
and 64 gate logits using two independent [GEMMs](../templates/basic_gemm/common.cuh).
Q uses 15 tiles of 128 columns per 64 tokens. The gate uses one tile
of 64 columns and writes BF16 logits to a `[tokens, 64]` buffer.
All layers reuse this 2 MiB buffer at 16,384 tokens.

```text
z[t,h] = BF16(dot(X[t], W_gate[h]) / sqrt(MODEL_DIM))
g[t,h] = sigmoid(z[t,h])
```

X and W here denote decoded INT8 ×8 values. Initialize the gate weights
independently with unit variance. Keeping the logit allows backward to
recompute the sigmoid. The gate multiplies the normalized head so RMSNorm
cannot cancel its effect. The saved offset excludes the gate.

### Learned head output RMSNorm

Each learned head normalizes its weighted sum across 32 channels.
RMSNorm cancels the common softmax denominator, so the kernel tracks
only the running maximum. For base-2 scores `s`, decoded values `V` and
final maximum `m`, the equations before U8 rounding are

```text
U       = sum(exp2(s - m) × V)
r       = rsqrt(mean(U²) + eps)
saved_m = m - log2(r)
A_code  = round_clamp(16 × g × U × r)
```

The sink seeds the maximum and accumulator. Real-token weights are
rounded to U8 at ×255 against the running maximum of each 16-key tile.
When the maximum rises, the previous sum is rescaled in FP32. The final
accumulator represents `U` at ×(255 × 8). Four lanes reduce the squared
norm, account for that scale and apply RMSNorm and the gate before INT8 rounding.
The ×16 output scale affects only the final store. The saved offset
continues to use the RMS multiplier for decoded values.
The [backward pass](backward.md#attention-backward-precision) can recover
the unrounded weight including `r` with `exp2(s - saved_m)`.

### Fixed positional heads

The last four heads provide local context without RoPE. Head 60 selects its
own V at the current position. Heads 61–63 select their respective V vectors
from one, two and three tokens back. When a token has insufficient history,
the attention kernel selects the head's normalized ×16 sink V codes.
This path handles six missing positions across the four heads.

Each token has one contiguous KV row. The first 3,840 bytes hold 60
interleaved K/V pairs and the last 128 bytes hold four V vectors.
The [KV writer](../cuda/gemm_b8.cuh) normalizes each trailing V directly
from its INT32 projection before rounding to INT8 ×16. The attention
kernel multiplies the selected V or sink codes by the **receiving** token's
gate, then rounds to INT8 again. Learned V uses the original linear
projection scale. Only learned heads need Q, K, sink K and folded offsets.
The temperature tensor has one FP32 value per head, with zeros in the
unused positional slots.

Set `N_POSITIONAL_HEADS` in `block.config.json` in groups of four, leaving
at least one learned group. Zero restores all learned heads. Regenerate
inputs with `python new_block.py --create-inputs` after changing the count
or either scale. Rust infers the learned head count from the Q weights.

## Papers that influenced the attention design

### Scalable-Softmax (SSMax)

As the context grows, more keys compete for attention. Even if one key
keeps the same score advantage over every other key, its share of the
softmax can shrink. [Scalable-Softmax](https://arxiv.org/abs/2501.19399)
addresses this by multiplying the logits by a factor that
grows logarithmically with the number of keys.

### Exclusive Self Attention (XSA)

The AttnRes history carries the current token's representation.
The idea of [Exclusive Self Attention](https://arxiv.org/abs/2603.09078)
is to encourage the attention branch to gather information from context.

The paper computes causal attention including the current position,
then subtracts the component of each head's output parallel to the
current value vector.

The learned heads use a **strict causal mask** before softmax.
At position `i`, a query can attend to the sink and to visible tokens
with `j < i`. Each learned head therefore sees only its sink at the first token.
