# Rationale

- I decided to split qk_norm_scales into separate q_norm_scales and k_norm_scales.
If we scale both sides, it is less likely that one of them will overflow with i8.

- For residual connection I use base-4 sigmoid and softplus.
In base 4, they both equal 0.5 when gate == 0.

## INT8 attention

Each packed KV head holds 32 K codes at ×16 followed by 32 V codes at ×8.
Per-head RMSNorm bounds each key component by √32, so ×16 fits in signed
INT8 and halves the rounding step. Sink keys use the same scale as K.
Q, sink V and the projection weights stay at ×8. Attention divides the
integer Q·K scores by 128 as part of temperature scaling.

Regenerate inputs with `python new_block.py --create-inputs` when switching
from ×8 keys. The old and new files have identical shapes and dtypes.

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

We instead use a **strict causal mask** before softmax.
At position `i`, a query can attend to the sink and to visible tokens
with `j < i`. The first token therefore attends only to the sink.
