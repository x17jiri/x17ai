#!/usr/bin/env python3
"""Check FFN dX against autograd using the actual stored GeGLU gradient."""

from pathlib import Path

import torch

from block_utils import F_WIDTH, MODEL_DIM, N_INPUTS, load_tensor
from new_block import ffn_f_projection
from verify_tensor import load_safetensor


def verify() -> None:
	root = Path("tmp/block_rust")
	dz = load_safetensor(root / "ffn_d_f_pregate_bf16.safetensors")
	dx = load_safetensor(root / "ffn_d_x_bf16.safetensors")
	if dz.dtype != torch.bfloat16 or dz.shape != (N_INPUTS, 2*F_WIDTH):
		raise ValueError("unexpected FFN preactivation gradient shape or dtype")
	if dx.dtype != torch.bfloat16 or dx.shape != (N_INPUTS, MODEL_DIM):
		raise ValueError("unexpected FFN input gradient shape or dtype")

	x = load_tensor("x_i8.safetensors", N_INPUTS, MODEL_DIM).float()
	weights = load_tensor("ffn_f_weights_i8.safetensors", 2*F_WIDTH, MODEL_DIM).float()
	error = norm = 0.0
	for inp, grad, actual in zip(x.split(512), dz.split(512), dx.split(512)):
		z = ffn_f_projection(inp.requires_grad_(), weights)
		ref, = torch.autograd.grad(z, inp, grad_outputs=grad.float())
		error += (actual.float() - ref).square().sum().item()
		norm += ref.square().sum().item()

	relative = (error / norm)**0.5
	print(f"FFN dX relative error against FP32 {relative:.6g}")
	if not relative < 0.002:
		raise ValueError("FFN dX exceeds BF16 rounding tolerance")


if __name__ == "__main__":
	verify()
