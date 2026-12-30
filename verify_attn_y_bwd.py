#!/usr/bin/env python3
"""Check both attention projection gradients against local FP32 autograd."""

from pathlib import Path

import torch

from block_utils import ATTN_WIDTH, MODEL_DIM, N_INPUTS, decode_i8, load_tensor
from new_block import attn_y_projection
from verify_tensor import check_weight_gradient, load_safetensor


def verify() -> None:
	root = Path("tmp/block_rust")
	a_path = root / "attn_out_i8.safetensors"
	a = load_safetensor(a_path)
	da = load_safetensor(root / "attn_d_a_bf16.safetensors")
	dw = load_safetensor(root / "attn_d_y_weights_f32.safetensors")
	if a.dtype != torch.int8 or a.shape != (N_INPUTS, ATTN_WIDTH):
		raise ValueError("unexpected attention output shape or dtype")
	if da.dtype != torch.bfloat16 or da.shape != a.shape:
		raise ValueError("unexpected attention gradient shape or dtype")
	dy = load_safetensor("tmp/block_torch/attn_d_y_bf16.safetensors")
	if dy.dtype != torch.bfloat16 or dy.shape != (N_INPUTS, MODEL_DIM):
		raise ValueError("unexpected output gradient shape or dtype")
	a = decode_i8(a, a_path).requires_grad_()
	w = load_tensor("attn_y_weights_i8.safetensors", MODEL_DIM, ATTN_WIDTH).float().requires_grad_()
	y = attn_y_projection(a, w)
	ref, = torch.autograd.grad(y, a, grad_outputs=dy.float(), retain_graph=True)
	error = (da.float() - ref).norm() / ref.norm()
	print(f"Attention dA relative error against FP32 {error:.6g}")
	if not error < 0.002:
		raise ValueError("attention dA exceeds BF16 rounding tolerance")
	check_weight_gradient("Attention dW_y", dw, y, w, dy)


if __name__ == "__main__":
	verify()
