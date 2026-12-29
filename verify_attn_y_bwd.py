#!/usr/bin/env python3
"""Check both attention projection gradients against local FP32 autograd."""

from pathlib import Path

import torch

from block_utils import ATTN_WIDTH, F8_DTYPE, MODEL_DIM, N_INPUTS, decode_i8, e4m3_ftz, load_tensor
from new_block import attn_y_projection
from verify_tensor import check_f8_steps, check_weight_gradient, ffn_grad_scale, load_safetensor


def verify() -> None:
	root = Path("tmp/block_rust")
	a_path = root / "attn_out_i8.safetensors"
	a = load_safetensor(a_path)
	da = load_safetensor(root / "attn_d_a_f8.safetensors")
	dw = load_safetensor(root / "attn_d_y_weights_f32.safetensors")
	if a.dtype != torch.int8 or a.shape != (N_INPUTS, ATTN_WIDTH):
		raise ValueError("unexpected attention output shape or dtype")
	if da.dtype != F8_DTYPE or da.shape != a.shape:
		raise ValueError("unexpected attention gradient shape or dtype")
	# The standalone runner uses the same dY fixture for both output projections.
	dy = load_safetensor("tmp/block_torch/ffn_d_y_f8.safetensors")
	if dy.dtype != F8_DTYPE or dy.shape != (N_INPUTS, MODEL_DIM):
		raise ValueError("unexpected output gradient shape or dtype")
	scale = ffn_grad_scale(N_INPUTS)
	a = decode_i8(a, a_path).requires_grad_()
	w = load_tensor("attn_y_weights_i8.safetensors", MODEL_DIM, ATTN_WIDTH).float().requires_grad_()
	y = attn_y_projection(a, w)
	# dA keeps dY's token scale outside the reduction over channels.
	ref, = torch.autograd.grad(y, a, grad_outputs=dy.float(), retain_graph=True)
	expected = e4m3_ftz(ref.clamp(-448, 448)).to(F8_DTYPE)
	check_f8_steps("Attention dA", da, expected)
	matches = int((da.float() == expected.float()).sum())
	error = ((da.float() - ref) * scale).norm() / (ref * scale).norm()
	print(f"Attention dA: {matches}/{da.numel()} exact E4M3 matches, peak={ref.abs().max():.5g}, decoded relative error={error:.6g}")
	if matches < 0.999 * da.numel() or not error < 0.03:
		raise ValueError("attention dA exceeds E4M3 rounding tolerance")
	# dW reduces over tokens, so each dY must be scaled before the MMA.
	check_weight_gradient("Attention dW_y", dw, y, w, dy)


if __name__ == "__main__":
	verify()
