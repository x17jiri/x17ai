# Attention temperature and gradient noise

Attention replay stores G in BF16 with the per-token scale applied.
Small rounding errors can change the sum of opposing contributions to
a head's temperature gradient. On one 16,384-token fixture the relative
error was 6.87% against autograd and 0.50% starting from the stored G.
All 60 learned heads agreed on the sign in that run.

With BF16 dY and dA, the standalone autograd check gave 6.10% relative
error and 0.56% starting from stored G. All 60 signs still agreed.
Run `python verify_attn_dq.py --full` to repeat that check.

The [stack experiment](docs/backward.md#bf16-gradient-experiment) used
a different input and reference. Feeding FP32 dA to the same replay and
backward operations isolates the effect of rounding dY and dA. The
temperature gradient differed by 8.49% with FP8 and 8.35% with BF16.
Both versions changed the sign of the same small gradient, from +0.049
to −0.018 and −0.064 respectively. The reference RMS across heads was 1.05.

In the initialized 64-layer stack, replaying AttnRes from the cached
offset at depth 63 changed 38 INT8 input codes across 16,384 tokens.
Compared with repeating the original forward calculation, the temperature
gradient differed by 1.30% in relative L2. One of 60 learned heads
changed sign, from −0.0015 to +0.0092.

The [temperature update](docs/backward.md#attention-query-and-temperature-gradients)
uses **one tenth of the base learning rate** for the learned per-head
multipliers (`1e-5` at a base rate of `1e-4`). The factor applies to
Lion's step size. Scaling the gradient
alone generally leaves the sign of the update unchanged.

Track each learned head's departure from 1.0 and its signed updates.
Check whether noisy gradients coincide with drift or worse validation
loss. If they do, try limiting the range around 1.0 or removing the
learned multiplier entirely while keeping the SSMax length factor.

# Sink V magnitude and training

We apply RMSNorm to each sink K and V before quantizing the weights.
This fixes the magnitude of each learned sink V up to INT8 rounding.
When a learned head mixes its sink with real tokens, it can change the
sink score or value direction, but it cannot independently shrink the
sink value toward zero while keeping a high score.

If training stalls, compare against a run with a trainable scalar gain
per learned sink V, initialized to one. Keep sink K and positional sink V
normalized in both runs. Check validation loss and how much the learned
gains depart from one.

# Attn forward precision

By enabling this line in attn_forward.cu:

```cpp
	if (0 && std::filesystem::exists("tmp/block_torch/attn_maxes_f32.bin")) {
```

The forward attention will use "max" values pre-calculated from pytorch.
This way it will do no rescaling which will eliminate error introduced
by the online softmax.

Current error with maxes:

	--- BF16 Tensor Compare ---
	A: tmp/block_torch/attn_out.bin
	B: tmp/block_cuda/attn_out.bin
	Shape: [16384, 32, 32]
	Max abs diff:     1.953125e-03
	Mean abs diff:    5.937132e-08
	Max pct diff:     9247.7180%, 3358.0647%, 622.7273%, 163.9175%, 23.5294%, 7.4074%
	(MIN_MAG after scaling each tensor to variance 1:
				1e-6,     1e-5,     1e-4,     1e-3,     1e-2,     1e-1)
	Exact bf16 match: 16714978/16777216 (99.63%)

Without:

	--- BF16 Tensor Compare ---
	A: tmp/block_torch/attn_out.bin
	B: tmp/block_cuda/attn_out.bin
	Shape: [16384, 32, 32]
	Max abs diff:     3.906250e-03
	Mean abs diff:    1.174604e-05
	Max pct diff:     165743.4814%, 25689.6301%, 5891.4894%, 1011.1111%, 149.3724%, 13.6126%
	(MIN_MAG after scaling each tensor to variance 1:
				1e-6,     1e-5,     1e-4,     1e-3,     1e-2,     1e-1)
	Exact bf16 match: 12181541/16777216 (72.61%)
