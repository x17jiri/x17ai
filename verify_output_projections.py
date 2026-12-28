#!/usr/bin/env python3
"""Check both ungated projections using the same quantized operands as CUDA."""

from pathlib import Path

import torch

from block_utils import ATTN_WIDTH, F8_DTYPE, F_WIDTH, MODEL_DIM, N_INPUTS, decode_i8, e4m3_ftz, load_tensor
from new_block import attn_y_projection, ffn_y_projection
from verify_tensor import check_f8_steps, load_safetensor


def verify(branch, activation, width, dtype, project):
	root = Path("tmp/block_rust")
	inp = load_safetensor(root / activation)
	actual = load_safetensor(root / f"{branch}_y_f8.safetensors")
	if inp.shape != (N_INPUTS, width) or inp.dtype != dtype:
		raise ValueError(f"{branch} unexpected projection input shape or dtype")
	if actual.shape != (N_INPUTS, MODEL_DIM) or actual.dtype != F8_DTYPE:
		raise ValueError(f"{branch} unexpected projection output shape or dtype")
	weights = load_tensor(f"{branch}_y_weights_i8.safetensors", MODEL_DIM, width).float()
	x = decode_i8(inp, activation) if dtype == torch.int8 else inp.float()
	y = project(x, weights)
	lo, hi = y.aminmax()
	print(f"{branch} Y before quantization: [{lo.item():.6f}, {hi.item():.6f}]")
	expected = e4m3_ftz(y).to(F8_DTYPE)
	check_f8_steps(f"{branch} Y", actual, expected)
	matches = (actual.view(torch.uint8) == expected.view(torch.uint8)).sum().item()
	print(f"{branch} Y: {matches}/{actual.numel()} exact E4M3 matches")
	# Permit adjacent codes only around a rounding boundary, including FTZ.
	low = e4m3_ftz(y - 2e-6).to(F8_DTYPE).float()
	high = e4m3_ftz(y + 2e-6).to(F8_DTYPE).float()
	if not ((actual.float() == low) | (actual.float() == high)).all():
		raise ValueError(f"{branch} projection exceeds E4M3 rounding tolerance")


if __name__ == "__main__":
	verify("attn", "attn_out_i8.safetensors", ATTN_WIDTH, torch.int8, attn_y_projection)
	verify("ffn", "ffn_f_f8.safetensors", F_WIDTH, F8_DTYPE, ffn_y_projection)
