#!/usr/bin/env python3
"""Compare the FFN output weight gradient with local FP32 autograd."""

from pathlib import Path

import torch

from block_utils import F8_DTYPE, F_WIDTH, MODEL_DIM, N_INPUTS, load_tensor
from new_block import ffn_y_projection
from verify_tensor import load_safetensor


def verify() -> None:
	root = Path("tmp/block_rust")
	f = load_safetensor(root / "ffn_f_f8.safetensors")
	dp = load_safetensor(root / "ffn_d_p_f8.safetensors")
	actual = load_safetensor(root / "ffn_d_y_weights_f32.safetensors")
	if f.dtype != F8_DTYPE or f.shape != (N_INPUTS, F_WIDTH):
		raise ValueError("unexpected FFN activation shape or dtype")
	if dp.dtype != F8_DTYPE or dp.shape != (N_INPUTS, 2*MODEL_DIM):
		raise ValueError("unexpected FFN projection gradient shape or dtype")
	weights = load_tensor("ffn_y_weights_i8.safetensors", 2*MODEL_DIM, F_WIDTH).float()
	weights.requires_grad_()
	# Differentiate only the projection, using exactly the FP8 values that entered CUDA.
	pairs = ffn_y_projection(f.float(), weights)
	expected, = torch.autograd.grad(pairs, weights, grad_outputs=dp.float())
	if actual.shape != weights.shape or actual.dtype != torch.float32:
		raise ValueError("unexpected FFN output weight gradient shape or dtype")
	actual = actual.double()
	expected = expected.double()
	diff = actual - expected
	scale = expected.norm()
	relative_error = diff.norm() / scale
	ratio = actual.norm() / scale
	cosine = (actual * expected).sum() / (actual.norm() * scale)
	print(
		f"FFN dW_y: relative RMS error={relative_error:.6g}, cosine={cosine:.10f}, "
		f"RMS ratio={ratio:.9f}, max abs error={diff.abs().max():.6g}"
	)
	# The tensor cores and CPU reduce the token dimension in different orders.
	# Check the full tensor as well as individual entries, including near zero.
	if not relative_error < 1e-5:
		raise ValueError("FFN dW_y relative RMS error exceeds the FP32 reduction tolerance")
	torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-4)


if __name__ == "__main__":
	verify()
