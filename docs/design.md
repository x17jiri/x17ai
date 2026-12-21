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
with X. The gate and update stay in registers.

For the learned heads, `attn_kv_fwd` also writes the K normalization
multipliers and `attn_fwd_i8` writes the softmax log-sums, both in FP32.

## Planned stack with Full Attention Residuals

Keep both gated residuals inside each block. Use [Full Attention
Residuals (AttnRes)](https://arxiv.org/abs/2603.15031) between blocks to
form the shared input X for the next attention and FFN branches.

At each token position, a learned query for the receiving block scores
the RMS-normalized representations from the original embedding and all
earlier blocks. A softmax over depth weights the corresponding unnormalized
values. Keep the full history available without grouping blocks into summaries.

The current block produces two FP8 outputs. Two decisions remain open
before implementing the stack. Should the attention and FFN outputs enter
the history separately or as one combined representation? How should the
weighted result be scaled and quantized for the next block's INT8 input?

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
