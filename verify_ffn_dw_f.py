#!/usr/bin/env python3
"""Check the FFN input weight gradient with the actual FP8 GeGLU backward output."""

from pathlib import Path

import torch

from block_utils import F8_DTYPE, F_WIDTH, MODEL_DIM, N_INPUTS, load_tensor
from new_block import ffn_f_projection
from verify_tensor import check_weight_gradient, load_safetensor


def verify() -> None:
	root = Path("tmp/block_rust")
	dz = load_safetensor(root / "ffn_d_f_pregate_f8.safetensors")
	if dz.dtype != F8_DTYPE or dz.shape != (N_INPUTS, 2*F_WIDTH):
		raise ValueError("unexpected FFN preactivation gradient shape or dtype")
	x = load_tensor("x_i8.safetensors", N_INPUTS, MODEL_DIM).float()
	weights = load_tensor("ffn_f_weights_i8.safetensors", 2*F_WIDTH, MODEL_DIM).float()
	weights.requires_grad_()
	pairs = ffn_f_projection(x, weights)
	expected, = torch.autograd.grad(pairs, weights, grad_outputs=dz.float())
	actual = load_safetensor(root / "ffn_d_f_weights_f32.safetensors")
	check_weight_gradient("FFN dW_f", actual, expected)


if __name__ == "__main__":
	verify()
