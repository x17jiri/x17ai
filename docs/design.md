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
The runner also saves the BF16 GeGLU factors for the
[FFN backward checks](backward.md). The standalone projection checks
share a full-magnitude BF16 gradient fixture.
The stack computes separate FFN and attention gradients with
[AttnRes backward](backward.md#full-attnres-backward).

### Attention output projection backward

AttnRes gathers `dY` in FP32 and rounds it directly to BF16 with each
token's scale included. Let `A` and `W_y` be the stored INT8 codes.

```text
attn_d_a          dA   = BF16(dY @ W_y / (8 × sqrt(ATTN_WIDTH)))
attn_d_y_weights  dW_y = dYᵀ @ A / (16 × sqrt(ATTN_WIDTH))
```

`dA` is the gradient of the gated, normalized head outputs. Both GEMMs
load BF16 gradients, convert INT8 codes to BF16 and accumulate in FP32.
Between them the graph replays attention to regenerate A and differentiate
the gate and output RMSNorm. The weight
GEMM updates the decoded weights with [Lion](backward.md#fused-lion-update).

### Attention input projection backward

Replay writes the BF16 gate-logit gradients into the last 64 columns
of `dQG = [dQ | dz]`. The query kernel fills the first 1920 columns.
The Q and gate weights occupy consecutive rows of `W_qg` on the GPU.
Forward still uses two independent projections. Packed `dKV` already
includes the RMSNorm derivatives for learned K and positional V.
With X and weights in INT8 codes, use `s = 1 / (8 × sqrt(MODEL_DIM))`.

```text
attn_d_x_qg        dX    = BF16(s × (dQG @ W_qg))
attn_d_x_kv        dX    = BF16(dX + s × (dKV @ W_kv))
attn_d_qg_weights  dW_qg = s × (dQGᵀ @ X)
attn_d_kv_weights  dW_kv = s × (dKVᵀ @ X)
```

The four GEMMs convert the INT8 operand to BF16 and accumulate in FP32.
The KV epilogue adds the stored Q and gate contribution before rounding the sum.
Each [Lion update](backward.md#attention-input-projections) follows the
last read of its own old weights.

### FFN output weight gradient

`ffn_d_y_weights` computes the gradient of the decoded output projection
weights from the incoming gradient `dY` and the GeGLU output `F`.

```text
dW_y = (GELU_VAR_FIX / sqrt(F_WIDTH)) * dYᵀ F

dY          [tokens, MODEL_DIM]    BF16
F           [tokens, F_WIDTH]      FP8 E4M3
dW_y        [MODEL_DIM, F_WIDTH]   FP32
```

The first loader transposes native BF16 gradients. The second transposes
FP8 activations and decodes them to BF16. The writer restores the original
column order and applies the projection scale after FP32 accumulation.

`verify_ffn_dw_y.py` differentiates the PyTorch projection with the same
saved F and incoming dY. This isolates the GEMM from earlier quantization
errors. The check compares all entries and the relative RMS error.

### FFN activation gradient and GeGLU backward

For each pair of scaled inputs `[g, u]`, `ffn_f_fwd` computes
`F = GELU(g) * u`. During replay it saves the two local derivatives
in BF16 and keeps F in E4M3.
The `ffn_d_f` kernel reads the original INT8 output weights and applies
these derivatives in the epilogue of the output projection backward.

```text
ffn_f_backvec    = BF16([u * GELU′(g), GELU(g)])
dF               = (GELU_VAR_FIX / sqrt(F_WIDTH)) * dY @ (W_y_i8 / 8)
ffn_d_f_pregate  = BF16(dF[..., None] * ffn_f_backvec)
```

`dF` stays in FP32 registers. Each lane loads eight BF16 factors for four
features directly from global memory and replaces them with interleaved
BF16 gradients `[dg, du]`. The cache and dZ share a single buffer of shape
`[tokens, 2 * F_WIDTH]`. At 16,384 tokens and width 2,048 it occupies
128 MiB. The graph reuses that allocation for packed dKV.

`verify_ffn_df.py` checks the saved factors against PyTorch autograd,
then checks the gradient using the stored factors. A second comparison
includes the effect of rounding the factors to BF16.

### FFN input weight gradient

`ffn_d_f_weights` uses the interleaved GeGLU gradients and the original
quantized input to differentiate the first projection.

```text
dW_f = ffn_d_f_pregateᵀ @ X_i8 / (8 * sqrt(MODEL_DIM))

ffn_d_f_pregate  [tokens, 2 * F_WIDTH]     BF16
X_i8             [tokens, MODEL_DIM]       INT8 ×8
dW_f             [2 * F_WIDTH, MODEL_DIM]  FP32
```

The second loader expands signed INT8 bytes to BF16. Each pair of output
rows corresponds to the gate and linear weights of one feature.
`verify_ffn_dw_f.py` compares the entire matrix with PyTorch autograd
using the same decoded X and stored BF16 preactivation gradients.

### FFN input gradient

`ffn_d_x` and `ffn_d_f` load native BF16 gradients. The transposed INT8
weight load gives each lane columns in order 0, 2, 1, 3. Both writers
restore contiguous column order before storing BF16.

```text
dX = BF16(ffn_d_f_pregate @ W_f_i8 / (8 * sqrt(MODEL_DIM)))
```

The output reuses the `dY` buffer. The next AttnRes step reads `dX`
directly, stores projected G in the history at RMS 8 and replaces
`dX` with BF16 attention dY. [The dX check](../verify_ffn_dx.py)
compares the result with FP32 autograd using the stored dZ.

### FFN Lion updates

The standalone runner stores both gradients in FP32 for verification.
With `--lion`, the stack uses [`b32::LionMatrixWriter`](../cuda/gemm_b32.cuh)
for both weight gradients. Each thread reduces over all tokens for its
weights, then updates the INT8 codes, signed INT16 remainders and BF16
momenta in place. The update uses the [vocabulary Lion equations](backward.md#fused-lion-update).
Each input gradient must read the pre-update weights, so the graph runs
`dF → update W_y → dX → update W_f`. Both updates consume full-magnitude
BF16 gradients.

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
row `depth - 2`. Row 0 feeds the first FFN. Row 55 mixes the embedding
and all 56 layer outputs for the [vocabulary head](../src/vocab.rs).
This final mixture reuses the X
workspace and needs no additional history slot.

```text
History[0..56] → final AttnRes + RMSNorm → X_vocab (INT8 ×8)
  X_vocab, W_vocab (INT8 ×8), next-token IDs (u16)
    └─ forward_dx → loss (FP32 nats), L (FP32 base 2), dX (BF16)
         ├─ optional AttnRes backward → final FFN dY (BF16), dQ[55] (FP32)
         │    └─ FFN replay and backward → update W_y and W_f, dX (BF16)
         │         └─ AttnRes backward → last attention dY (BF16), dQ[54] (FP32)
         │              ├─ Replay AttnRes → X_attn (INT8 ×8) → Q, gate logits and KV
         │              ├─ Attention projection backward → dA (BF16)
         │              └─ Replay attention with Q, gate logits, KV and dA
         │                   └─ A (INT8 ×16), G (BF16), dz (BF16)
         │                        ├─ A and dY → update W_y
         │                        ├─ G, Q, KV and offsets → dQ (BF16), dTemperature partials (FP32)
         │                        │    ├─ after dKV → reduce dTemperature and update learned temperatures
         │                        │    ├─ sink partials and positional G → update sink K and V
         │                        │    └─ [dQ | dz], W_qg, X_attn → write dX (BF16), update W_qg
         │                        └─ G, Q, KV, offsets and kv_rrms → packed dKV (BF16)
         │                             └─ dKV, W_kv, X_attn → add to dX (BF16), update W_kv
         └─ optional backward_lion using X_vocab, W_vocab, targets and L
              → overwrite W_vocab, INT16 remainder and BF16 momentum
```

History slot 0 holds the whole `[tokens, MODEL_DIM]` embedding matrix.
For token IDs, the [embedding kernel](../cuda/embedding.cu)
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
`saved_m[depth - 2, token]`. Row 0 belongs to the first FFN and row 55 to
the vocabulary head in the 56-layer stack. With base-2 scores, running maximum `m`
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

[AttnRes backward](backward.md#full-attnres-backward) uses the folded
weights to reconstruct the mixture and compute gradients. The standalone
cached replay also uses them to reconstruct INT8 X, skipping the running
maximum and final RMS reduction. This changes the FP32 operation order and
can change rounding near a quantization boundary. The training graph
repeats the original forward computation for both branch inputs.

### Training with history and cached statistics

Keep the embedding and layer outputs in E4M3 history, plus their per-token
FP32 score multipliers. At 16,384 tokens and width 2,048, 56 layers plus the
embedding take 1,824 MiB of codes and 3.5625 MiB of source statistics.
The 56 rows of folded offsets use another 3.5 MiB. Reuse
one workspace across layers for the normalized input and branch tensors.

| Forward kernel | Initial pass | Recompute before backward |
|---|---|---|
| AttnRes | Cache newest history RRMS and save a folded offset at depths ≥ 2 | Run the same kernel on the live history prefix for both FFN and attention |
| Q and gate projections | Write Q and BF16 gate logits to scratch | Recompute both from X |
| KV projection | Write KV and keep K and positional V multipliers | Reconstruct KV |
| Attention | Keep folded offsets, reuse A after the output projection | Replay A and compute G and dz in the epilogue |
| FFN input projection | Write F, omit `backvec` | Also save both GeGLU factors |
| Output projection | Append Y to history | Skip this projection |

The 28 attention layers share one 32 MiB INT8 output buffer at 16,384
tokens and width 2,048. FFN backward borrows it for the FFN input while
the vocabulary update reads X. Once that update finishes, attention
backward can reuse X. Every attention layer follows the same replay
sequence, including the last one. AttnRes repeats its forward summation
to reproduce X exactly. Replaying from the folded offset can change an
INT8 rounding decision and make the projected Q and KV inconsistent
with the saved attention offsets. The Q, gate and KV projections run
independently and leave the forward KV multipliers intact.

Attention replay repeats the original INT8 attention scan with the
same running maxima, U8 rounding and sink contributions. The epilogue
uses the FP32 normalized head in registers for [gate and RMSNorm
backward](backward.md#attention-backward-precision). It regenerates A
with the forward rounding path and leaves the original folded offsets
unchanged. Positional heads read V from the appropriate lag or sink.
Replay replaces BF16 dA with BF16 G in place. At the default dimensions
they share a 64 MiB buffer. BF16 dz occupies 2 MiB of the 62 MiB dQG
matrix. The [sink partials](backward.md#sink-gradients) reuse the AttnRes
query reduction workspace. The [attention
query kernel](backward.md#attention-query-and-temperature-gradients) reads
G directly. It writes 60 MiB of BF16 query gradients and 240 KiB of
temperature partials. Once dQ and dKV finish, one kernel reduces the
partials to 64 FP32 values and updates the learned temperatures with Lion.
The [KV gradient kernel](backward.md#packed-kv-projection-gradient) writes
124 MiB of BF16 in the forward KV layout. It differentiates the projection
RMSNorm for learned K and positional V before the store. Both dQ and dKV
include the receiver scale and feed the [projection GEMMs](#attention-input-projection-backward)
directly. X stays live through both input weight updates.
The output weight update must finish reading dY before dX overwrites it.

The linear output projection backward
needs its input, original weights and incoming gradient. It can skip
reconstructing Y. Finish the branch and its AttnRes backward before
reusing the workspace. [AttnRes backward](backward.md#full-attnres-backward)
replaces each retired history slot with G in E4M3 at RMS 8. Its cached
key multiplier becomes the FP32 decode scale. A shared 64 MiB BF16
buffer holds vocabulary dX, FFN dY, FFN dX, attention dY, the combined
Q, gate and KV input gradient, and finally the embedding dY.
The 128 MiB dZ workspace later holds the 124 MiB packed dKV. During training,
the 32 MiB E4M3 FFN activation uses the first half of the attention dA
buffer. With backward disabled it uses the first half of vocabulary dX
when the head is present.

The standard model keeps [Lion state](backward.md#resident-training-buffers)
for all 28 pairs, both token tables and the AttnRes queries on the GPU during training.
The [backward graph](graphs/attn_backward.png) shows the final attention
layer. Its two input weight updates release the shared scratch for the
preceding pair. Repeat through the first attention layer. Once both
input weight updates in pair 0 finish, depth-one AttnRes backward gathers
the embedding gradient using the original queries. The [query update](backward.md#attnres-query-update)
and [sparse embedding update](backward.md#sparse-embedding-update) can then run in parallel.
With the standard test inputs, `cargo test --bin x17ai history_only_forward -- --ignored`
compares KV, A and F byte for byte with and without the optional writes.
It also compares in-place dZ against a separate BF16 output byte for byte.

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

### Sliding windows

The stack repeats an eight-layer schedule over attention layers. FFNs
and AttnRes queries do not advance it. The 56-layer model has 28 attention
layers, so attention layers 8, 16 and 24 see the full causal prefix.

| Attention layer within each cycle | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous tokens | 128 | 256 | 512 | 1,024 | 2,048 | 4,096 | 8,192 | All |

At query position `t`, a learned head sees its sink and real tokens
`max(0, t - W) <= s < t`. For unlimited attention, the lower bound is zero.
SSMax uses the visible count, so its length factor stops growing once
the window fills. The four fixed positional heads keep their original
lags. The same [layer arguments](../src/layers.rs) supply the window to
forward, replay, dQ and dK/dV.

### Kernel layout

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
