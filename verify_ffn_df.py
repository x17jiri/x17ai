#!/usr/bin/env python3
"""Check the GeGLU cache and fused projection backward against local autograd."""

import math
from pathlib import Path

import torch

from block_utils import F8_DTYPE, FFN_DZ_SCALE, F_WIDTH, MODEL_DIM, N_INPUTS, e4m3_ftz, load_tensor
from new_block import ffn_y_projection, geglu
from verify_tensor import check_f8_steps, ffn_grad_scale, load_safetensor


def load_fp8(name: str, width: int, root: str = "tmp/block_rust") -> torch.Tensor:
	t = load_safetensor(Path(root) / f"{name}_f8.safetensors")
	if t.dtype != F8_DTYPE or t.shape != (N_INPUTS, width):
		raise ValueError(f"{name} has unexpected dtype or shape: {t.dtype} {t.shape}")
	return t


def verify() -> None:
	x = load_tensor("x_i8.safetensors", N_INPUTS, MODEL_DIM).float()
	wf = load_tensor("ffn_f_weights_i8.safetensors", 2*F_WIDTH, MODEL_DIM).float()
	wy = load_tensor("ffn_y_weights_i8.safetensors", MODEL_DIM, F_WIDTH).float()
	dy = load_fp8("ffn_d_y", MODEL_DIM, "tmp/block_torch")
	cache = load_fp8("ffn_f_backvec", 2*F_WIDTH)
	output = load_fp8("ffn_d_f_pregate", 2*F_WIDTH)

	matches = [0, 0]
	stats = torch.zeros((2, 4), dtype=torch.float64)
	scale = ffn_grad_scale(N_INPUTS)
	for inp, grad, factors, actual, s in zip(
		x.split(512), dy.split(512), cache.split(512), output.split(512), scale.split(512),
	):
		z = ((inp @ wf.T) / math.sqrt(MODEL_DIM)).requires_grad_()
		f = geglu(z)
		# The projection is linear in F, so its input gradient depends only on dY and W_y.
		y = ffn_y_projection(f, wy)
		df, = torch.autograd.grad(y, f, grad_outputs=grad.float(), retain_graph=True)
		derivatives, = torch.autograd.grad(f.sum(), z, retain_graph=True)
		cached_grad = (df * FFN_DZ_SCALE).unsqueeze(-1) * factors.float().unflatten(-1, (F_WIDTH, 2))
		for i, (name, stored, reference) in enumerate((
			("GeGLU backvec", factors, derivatives),
			("GeGLU backward", actual, cached_grad.flatten(-2)),
		)):
			expected = e4m3_ftz(reference.clamp(-448, 448)).to(F8_DTYPE)
			check_f8_steps(name, stored, expected)
			matches[i] += int((stored.float() == expected.float()).sum())

		# Decode both the shared per-token multiplier and the fixed dZ storage factor.
		decoded, = torch.autograd.grad(y, z, grad_outputs=grad.float() * s)
		dz_scale = s / FFN_DZ_SCALE
		for i in range(2):
			a, b = (actual[:, i::2].float() * dz_scale).double(), decoded[:, i::2].double()
			stats[i, 0] += a.square().sum()
			stats[i, 1] += b.square().sum()
			stats[i, 2] += (a*b).sum()
			stats[i, 3] += (a-b).square().sum()

	for name, count in zip(("backvec", "backward with stored factors"), matches):
		print(f"GeGLU {name}: {count}/{cache.numel()} exact E4M3 matches")
		if count < 0.999 * cache.numel():
			raise ValueError(f"GeGLU {name} has fewer than 99.9% exact E4M3 matches")
	for name, (aa, bb, ab, error) in zip(("gate", "linear"), stats.tolist()):
		relative = math.sqrt(error / bb)
		cosine = ab / math.sqrt(aa * bb)
		ratio = math.sqrt(aa / bb)
		print(f"GeGLU d{name}: relative RMS error={relative:.6g}, cosine={cosine:.8f}, RMS ratio={ratio:.8f}")
		if not relative < 0.05:
			raise ValueError(f"GeGLU d{name} exceeds the two-rounding error tolerance")


if __name__ == "__main__":
	verify()
