# Rationale

- I decided to split qk_norm_scales into separate q_norm_scales and k_norm_scales.
If we scale both sides, it is less likely that one of them will overflow with i8.

- For residual connection I use base-4 sigmoid and softplus.
In base 4, they both equal 0.5 when gate == 0.

## Forward pass

The six CUDA kernels below use INT8 projection weights at ×8. The diagram
shows the activations stored between kernels. FP8 uses the E4M3 format.

```text
X (INT8 ×8)
│
├── attn_q_fwd    Q projection ─────────────── Q (INT8 ×8) ───┐
├── attn_kv_fwd   KV projection ┬─ K RMSNorm ─ K (INT8 ×16) ──┤
│                               └───────────── V (INT8 ×8) ───┤
│                                                             │
│   attn_fwd_i8   Attention (60 learned + 4 fixed heads) ◄────┘
│                 └── A (INT8 ×8)
│                     │
├── attn_y_fwd    Gated residual (X, A) ── Attention output (FP8)
│
├── ffn_f_fwd     FFN projection + GeGLU
│                 └── F (FP8)
│                     │
└── ffn_y_fwd_f8  Gated residual (X, F) ── FFN output (FP8)
```

Both branches read the same X. Each gated residual kernel projects its
branch activation (A or F) into a gate and an update, then combines them
with X. The gate and update stay in registers. Each kernel also writes
an FP8 E4M3 tensor of shape `[tokens, 2 * MODEL_DIM]` for backward.
Its interleaved pairs `[c, b]` follow the gate and update column order.

For gate `g`, update `u` and `a = sigmoid₄(-g)`, the forward output is
`Y = aX + bu`. The kernel computes both factors before rounding Y.

- `c = (1 - a) * (u - ln(4) * aX)` gives `dg = dY * c`.
- `b = softplus₄(g)` gives `du = dY * b`.

For the learned heads, `attn_kv_fwd` also writes the K normalization
multipliers and `attn_fwd_i8` writes the softmax log-sums, both in FP32.

## Gated residual backward

The standalone `residual_bwd_f8` kernel runs once per residual. It reads
`dY` and the cached pairs, reconstructs `a = 2^(-2b)` from the rounded b,
and writes `dX_skip = dY * a` and interleaved `dP = [dg, du]`. All four
tensors use FP8 E4M3. The projection input and weight gradients can both
use dP. Projection scaling belongs in those matmuls.

Each block has 128 threads, each processing four contiguous dY elements
in registers. The flattened dY size must be a multiple of 512.
Until there is an upstream gradient source, the Rust runner tests each
residual with the independent loss `sum(Y²) / 2`, giving `dY = Y`.

## FFN output weight gradient

`ffn_d_y_weights` computes the gradient of the decoded output projection
weights from the residual gradient `dP` and the GeGLU output `F`.

```text
dW_y = (GELU_VAR_FIX / sqrt(F_WIDTH)) * dPᵀ F

dP    [tokens, 2 * MODEL_DIM]    FP8 E4M3
F     [tokens, F_WIDTH]          FP8 E4M3
dW_y  [2 * MODEL_DIM, F_WIDTH]   FP32
```

The forward projection divides by eight to decode INT8 weights. Neither
input to this backward GEMM needs that conversion. Both loaders transpose
FP8 tiles as they read shared memory and expand them to BF16 for the tensor
cores. The writer applies the projection scale after FP32 accumulation and
restores the interleaved gate and update rows.

`verify_ffn_dw_y.py` differentiates the PyTorch projection with the same
saved F and incoming dP. This isolates the GEMM from earlier quantization
errors. The check compares all entries and the relative RMS error.

## FFN activation gradient and GeGLU backward

For each pair of scaled inputs `[g, u]`, `ffn_f_fwd` computes
`F = GELU(g) * u` and saves the two local derivatives in FP8 E4M3.
The `ffn_d_f` kernel reads the original INT8 output weights and applies
these derivatives in the epilogue of the output projection backward.

```text
ffn_f_backvec    = [u * GELU′(g), GELU(g)]
dF               = (GELU_VAR_FIX / sqrt(F_WIDTH)) * dP @ (W_y_i8 / 8)
ffn_d_f_pregate  = [dF * u * GELU′(g), dF * GELU(g)]
```

`dF` stays in FP32 registers. The epilogue writes interleaved FP8
`[dg, du]` pairs in the column order needed by the input projection's
`dX` and `dW_f` matmuls. Both the cache and the gradient have shape
`[tokens, 2 * F_WIDTH]`. At 16,384 tokens and width 2,048 each occupies
64 MiB. A separate FP8 `dF` would take another 32 MiB.

`verify_ffn_df.py` checks the saved factors against PyTorch autograd,
then checks the gradient using the stored factors. It also measures the
combined error of both FP8 roundings against autograd with the same `dP`.

## Planned stack with Full Attention Residuals

Keep both gated residuals and use [Full Attention
Residuals (AttnRes)](https://arxiv.org/abs/2603.15031) before each
attention and FFN layer. Each layer has its own learned query and input.

At each token position, the query for the receiving layer scores
the RMS-normalized representations from the original embedding and all
earlier layers. A softmax over depth weights the corresponding unnormalized
values. Keep the full history available without grouping blocks into summaries.

The attention output enters the history before the FFN receives its input.
During backward, the FFN and its AttnRes must therefore contribute to
`dY_attn` before the attention residual backward kernel runs. Scaling and
quantization of each layer's INT8 input remain open.

## INT8 attention

Each learned head holds 32 K codes at ×16 followed by 32 V codes at ×8.
Per-head RMSNorm bounds each key component by √32, so ×16 fits in signed
INT8 and halves the rounding step. Sink keys use the same scale as K.
Q, sink V and the projection weights stay at ×8. Attention divides the
integer Q·K scores by 128 as part of temperature scaling.

### Fixed positional heads

The last four heads provide local context without RoPE. Head 60 copies its
own V at the current position. Heads 61–63 copy their respective V vectors
from one, two and three tokens back. When a token has insufficient history,
the head copies its own sink V. These copies preserve the INT8 codes and
skip the 1.5 correction used after weighted averaging. The residual gate
therefore sees 32 features directly from the current token even at position zero.

Each token has one contiguous KV row. The first 3,840 bytes hold 60
interleaved K/V pairs and the last 128 bytes hold four V vectors. The
final projection tile only scales V. Only learned heads need Q, K, sink K,
temperature, K reciprocal RMS and softmax statistics. The last group of
four heads takes a separate path in the attention kernel, so the output
projection still consumes 2,048 features.

Set `N_POSITIONAL_HEADS` in `block.config.json` in groups of four, leaving
at least one learned group. Zero restores all learned heads. Regenerate
inputs with `python new_block.py --create-inputs` after changing the count
or the key scale. Rust infers the learned head count from the Q weights.

## Papers that influenced the attention design

### Scalable-Softmax (SSMax)

As the context grows, more keys compete for attention. Even if one key
keeps the same score advantage over every other key, its share of the
softmax can shrink. [Scalable-Softmax](https://arxiv.org/abs/2501.19399)
addresses this by multiplying the logits by a factor that
grows logarithmically with the number of keys.

### Exclusive Self Attention (XSA)

The residual path already carries the current token's representation.
The idea of [Exclusive Self Attention](https://arxiv.org/abs/2603.09078)
is to encourage the attention branch to gather information from context.

The paper computes causal attention including the current position,
then subtracts the component of each head's output parallel to the
current value vector.

The learned heads use a **strict causal mask** before softmax.
At position `i`, a query can attend to the sink and to visible tokens
with `j < i`. Each learned head therefore sees only its sink at the first token.
