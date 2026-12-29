#!/usr/bin/env python3
"""Check FFN dX against autograd using the actual stored GeGLU gradient."""

import math
from pathlib import Path

import torch

from block_utils import F8_DTYPE, FFN_DZ_SCALE, F_WIDTH, MODEL_DIM, N_INPUTS, e4m3_ftz, load_tensor
from new_block import ffn_f_projection
from verify_tensor import check_f8_steps, ffn_grad_scale, load_safetensor


def verify() -> None:
	root = Path("tmp/block_rust")
	dz = load_safetensor(root / "ffn_d_f_pregate_f8.safetensors")
	dx = load_safetensor(root / "ffn_d_x_f8.safetensors")
	scale = load_safetensor(root / "ffn_d_x_scale_f32.safetensors")
	if dz.dtype != F8_DTYPE or dz.shape != (N_INPUTS, 2*F_WIDTH):
		raise ValueError("unexpected FFN preactivation gradient shape or dtype")
	if dx.dtype != F8_DTYPE or dx.shape != (N_INPUTS, MODEL_DIM):
		raise ValueError("unexpected FFN input gradient shape or dtype")
	if scale.dtype != torch.float32 or not torch.equal(scale, ffn_grad_scale(N_INPUTS).squeeze(1)):
		raise ValueError("FFN dX must retain the dY multipliers")

	x = load_tensor("x_i8.safetensors", N_INPUTS, MODEL_DIM).float()
	weights = load_tensor("ffn_f_weights_i8.safetensors", 2*F_WIDTH, MODEL_DIM).float()
	matches = 0
	error = norm = peak = 0.0
	for inp, grad, actual, s in zip(x.split(512), dz.split(512), dx.split(512), scale.split(512)):
		z = ffn_f_projection(inp.requires_grad_(), weights)
		ref, = torch.autograd.grad(z, inp, grad_outputs=grad.float() / FFN_DZ_SCALE)
		peak = max(peak, ref.abs().max().item())
		expected = e4m3_ftz(ref.clamp(-448, 448)).to(F8_DTYPE)
		check_f8_steps("FFN dX", actual, expected)
		matches += int((actual.float() == expected.float()).sum())
		error += ((actual.float() - ref) * s[:, None]).square().sum().item()
		norm += (ref * s[:, None]).square().sum().item()

	relative = math.sqrt(error / norm)
	print(f"FFN dX: {matches}/{dx.numel()} exact E4M3 matches, peak={peak:.5g}, decoded relative error={relative:.6g}")
	if matches < 0.999 * dx.numel() or not relative < 0.03:
		raise ValueError("FFN dX exceeds E4M3 rounding tolerance")


if __name__ == "__main__":
	verify()
