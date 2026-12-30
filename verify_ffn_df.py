#!/usr/bin/env python3
"""Check the GeGLU cache and fused projection backward against local autograd."""

import math

import torch

from block_utils import F_WIDTH, MODEL_DIM, N_INPUTS, load_tensor
from new_block import ffn_y_projection, geglu
from verify_tensor import load_safetensor


def verify() -> None:
	x = load_tensor("x_i8.safetensors", N_INPUTS, MODEL_DIM).float()
	wf = load_tensor("ffn_f_weights_i8.safetensors", 2*F_WIDTH, MODEL_DIM).float()
	wy = load_tensor("ffn_y_weights_i8.safetensors", MODEL_DIM, F_WIDTH).float()
	dy = load_safetensor("tmp/block_torch/d_y_bf16.safetensors")
	cache = load_safetensor("tmp/block_rust/ffn_f_backvec_bf16.safetensors")
	output = load_safetensor("tmp/block_rust/ffn_d_f_pregate_bf16.safetensors")
	if dy.dtype != torch.bfloat16 or dy.shape != (N_INPUTS, MODEL_DIM):
		raise ValueError("unexpected FFN dY")
	if cache.dtype != torch.bfloat16 or cache.shape != (N_INPUTS, 2*F_WIDTH):
		raise ValueError("unexpected GeGLU factors")
	if output.dtype != torch.bfloat16 or output.shape != cache.shape:
		raise ValueError("unexpected FFN dZ")

	matches = 0
	factor_error = factor_norm = 0.0
	error = norm = 0.0
	stats = torch.zeros((2, 4), dtype=torch.float64)
	for inp, grad, factors, actual in zip(
		x.split(512), dy.split(512), cache.split(512), output.split(512),
	):
		z = ((inp @ wf.T) / math.sqrt(MODEL_DIM)).requires_grad_()
		f = geglu(z)
		# The projection is linear in F, so its input gradient depends only on dY and W_y.
		y = ffn_y_projection(f, wy)
		df, = torch.autograd.grad(y, f, grad_outputs=grad.float(), retain_graph=True)
		derivatives, = torch.autograd.grad(f.sum(), z, retain_graph=True)
		# Allow BF16 rounding and a small absolute error from tanh.approx
		# near saturation, where the gate derivative approaches zero.
		torch.testing.assert_close(factors.float(), derivatives, rtol=0.004, atol=1e-4)
		matches += int((factors == derivatives.bfloat16()).sum())
		factor_error += (factors.float() - derivatives).square().sum().item()
		factor_norm += derivatives.square().sum().item()

		# Isolate the BF16 writer by using exactly the factors read by CUDA.
		cached_grad = (df.unsqueeze(-1) * factors.float().unflatten(-1, (F_WIDTH, 2))).flatten(-2)
		error += (actual.float() - cached_grad).square().sum().item()
		norm += cached_grad.square().sum().item()
		decoded, = torch.autograd.grad(y, z, grad_outputs=grad.float())
		for i in range(2):
			a, b = actual[:, i::2].double(), decoded[:, i::2].double()
			stats[i, 0] += a.square().sum()
			stats[i, 1] += b.square().sum()
			stats[i, 2] += (a*b).sum()
			stats[i, 3] += (a-b).square().sum()

	print(f"GeGLU backvec {matches}/{cache.numel()} exact BF16 matches")
	relative = math.sqrt(factor_error / factor_norm)
	print(f"GeGLU factor relative error {relative:.6g}")
	if not relative < 0.002:
		raise ValueError("GeGLU factors exceed BF16 rounding tolerance")
	relative = math.sqrt(error / norm)
	print(f"GeGLU dZ with stored factors relative error {relative:.6g}")
	if not relative < 0.002:
		raise ValueError("GeGLU dZ exceeds BF16 rounding tolerance")
	for name, (aa, bb, ab, error) in zip(("gate", "linear"), stats.tolist()):
		relative = math.sqrt(error / bb)
		cosine = ab / math.sqrt(aa * bb)
		ratio = math.sqrt(aa / bb)
		print(f"GeGLU d{name}: relative RMS error={relative:.6g}, cosine={cosine:.8f}, RMS ratio={ratio:.8f}")
		if not relative < 0.003:
			raise ValueError(f"GeGLU d{name} exceeds the BF16 factor and gradient rounding tolerance")


if __name__ == "__main__":
	verify()
