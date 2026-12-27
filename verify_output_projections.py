#!/usr/bin/env python3
"""Check both ungated projections using the same quantized operands as CUDA."""

from pathlib import Path

import torch

from block_utils import ATTN_WIDTH, F8_DTYPE, FIXED_I8_SCALE, F_WIDTH, MODEL_DIM, N_INPUTS, decode_i8, load_tensor
from new_block import attn_y_projection, ffn_y_projection
from verify_tensor import load_safetensor


def verify(branch, activation, width, dtype, project):
	root = Path("tmp/block_rust")
	inp = load_safetensor(root / activation)
	actual = load_safetensor(root / f"{branch}_y_i8.safetensors")
	if inp.shape != (N_INPUTS, width) or inp.dtype != dtype:
		raise ValueError(f"{branch} unexpected projection input shape or dtype")
	if actual.shape != (N_INPUTS, MODEL_DIM) or actual.dtype != torch.int8:
		raise ValueError(f"{branch} unexpected projection output shape or dtype")
	weights = load_tensor(f"{branch}_y_weights_i8.safetensors", MODEL_DIM, width).float()
	x = decode_i8(inp, activation) if dtype == torch.int8 else inp.float()
	y = project(x, weights)
	lo, hi = y.aminmax()
	print(f"{branch} Y before quantization: [{lo.item():.6f}, {hi.item():.6f}]")
	codes = (y * FIXED_I8_SCALE).clamp(-127, 127)
	error = (actual.float() - codes).abs().max().item()
	matches = (actual == codes.round()).sum().item()
	print(f"{branch} Y: {matches}/{actual.numel()} exact INT8 matches, max rounding error {error:.6g}")
	# Allow small accumulation differences around a rounding midpoint.
	if not error <= 0.501:
		raise ValueError(f"{branch} projection exceeds INT8 rounding tolerance")


if __name__ == "__main__":
	verify("attn", "attn_out_i8.safetensors", ATTN_WIDTH, torch.int8, attn_y_projection)
	verify("ffn", "ffn_f_f8.safetensors", F_WIDTH, F8_DTYPE, ffn_y_projection)
