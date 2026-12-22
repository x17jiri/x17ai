#!/usr/bin/env python3
"""Check both residual caches against autograd and the backward kernel against the stored factors."""

import math
from pathlib import Path

import torch

from block_utils import FIXED_I8_SCALE, F8_DTYPE, GELU_VAR_FIX, MODEL_DIM, N_INPUTS, e4m3_ftz, load_tensor
from new_block import gated_residual
from verify_tensor import check_f8_steps, load_safetensor


def check_gradient(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
	# Apply the project's flush threshold before rounding. CUDA rounds ties
	# away from zero and saturates at 448.
	expected = e4m3_ftz(expected)
	# Use midpoints between adjacent E4M3 values to avoid PyTorch's ties-to-even cast.
	values = torch.arange(127, dtype=torch.uint8).view(F8_DTYPE).float()
	midpoints = (values[1:] + values[:-1]) / 2
	codes = torch.bucketize(expected.abs(), midpoints, right=True, out_int32=True)
	codes |= (expected < 0).int() << 7
	if not torch.equal(actual.view(torch.uint8), codes.byte()):
		raise ValueError(f"{name} differs from the rounded residual gradient")


def verify_backward(branch: str, root: Path, cache: torch.Tensor) -> None:
	# The runner uses dY = Y for each independent residual.
	dy = load_safetensor(root / f"{branch}_y_f8.safetensors")
	dx = load_safetensor(root / f"{branch}_d_x_skip_f8.safetensors")
	dp = load_safetensor(root / f"{branch}_d_p_f8.safetensors")
	if dx.shape != dy.shape or dp.shape != cache.shape or dx.dtype != F8_DTYPE or dp.dtype != F8_DTYPE:
		raise ValueError(f"{branch} unexpected residual gradient shape or dtype")
	for grad, factors, skip, pairs in zip(dy.split(512), cache.split(512), dx.split(512), dp.split(512)):
		d = grad.float()
		c, b = factors.float().unflatten(-1, (-1, 2)).unbind(-1)
		check_gradient(f"{branch} dX_skip", skip, d * torch.exp2(-2 * b))
		check_gradient(f"{branch} dGate", pairs[:, 0::2], d * c)
		check_gradient(f"{branch} dUpdate", pairs[:, 1::2], d * b)
	print(f"{branch} residual backward matches all E4M3 reference bytes")


def verify(branch: str, activation: str, scale: float, x: torch.Tensor) -> None:
	root = Path("tmp/block_rust")
	# Use the actual projection inputs to isolate the residual from upstream rounding.
	inputs = load_safetensor(root / activation)
	inputs = inputs.float() / FIXED_I8_SCALE if inputs.dtype == torch.int8 else inputs.float()
	width = inputs.shape[1]
	weights = load_tensor(f"{branch}_y_weights_i8.safetensors", 2*MODEL_DIM, width).float()
	cache = load_safetensor(root / f"{branch}_y_backvec_f8.safetensors")
	if cache.dtype != F8_DTYPE or cache.shape != (N_INPUTS, 2*MODEL_DIM):
		raise ValueError(f"{branch} unexpected backvec {cache.dtype} {cache.shape}")
	verify_backward(branch, root, cache)

	# With dY = 1, each interleaved projection gradient is exactly [c, b].
	matches = [0, 0]
	for inp, residual, stored in zip(inputs.split(512), x.split(512), cache.split(512)):
		pairs = ((inp @ weights.T) * (scale / math.sqrt(width))).requires_grad_()
		grad, = torch.autograd.grad(gated_residual(residual, pairs).sum(), pairs)
		expected = e4m3_ftz(grad).to(F8_DTYPE)
		check_f8_steps(f"{branch} backvec", stored, expected)
		actual = stored.float()
		expected = expected.float()
		for i in range(2):
			matches[i] += (actual[:, i::2] == expected[:, i::2]).sum().item()
	for name, count in zip(("c", "b"), matches):
		if count < 0.999 * x.numel():
			raise ValueError(f"{branch} {name} has fewer than 99.9% exact E4M3 matches")
		print(f"{branch} {name}: {count}/{x.numel()} exact E4M3 matches")


if __name__ == "__main__":
	x = load_tensor("x_i8.safetensors", N_INPUTS, MODEL_DIM).float()
	verify("attn", "attn_out_i8.safetensors", 1.0, x)
	verify("ffn", "ffn_f_f8.safetensors", GELU_VAR_FIX, x)
