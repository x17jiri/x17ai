#!/usr/bin/env python3
"""Compare the FFN output weight gradient with local FP32 autograd."""

from pathlib import Path

import torch

from block_utils import F8_DTYPE, F_WIDTH, MODEL_DIM, N_INPUTS, load_tensor
from new_block import ffn_y_projection
from verify_tensor import check_weight_gradient, load_safetensor


def verify() -> None:
	root = Path("tmp/block_rust")
	f = load_safetensor(root / "ffn_f_f8.safetensors")
	dy = load_safetensor(Path("tmp/block_torch/ffn_d_y_f8.safetensors"))
	actual = load_safetensor(root / "ffn_d_y_weights_f32.safetensors")
	if f.dtype != F8_DTYPE or f.shape != (N_INPUTS, F_WIDTH):
		raise ValueError("unexpected FFN activation shape or dtype")
	if dy.dtype != F8_DTYPE or dy.shape != (N_INPUTS, MODEL_DIM):
		raise ValueError("unexpected FFN projection gradient shape or dtype")
	weights = load_tensor("ffn_y_weights_i8.safetensors", MODEL_DIM, F_WIDTH).float()
	weights.requires_grad_()
	# Differentiate only the projection, using exactly the FP8 values that entered CUDA.
	y = ffn_y_projection(f.float(), weights)
	expected, = torch.autograd.grad(y, weights, grad_outputs=dy.float())
	check_weight_gradient("FFN dW_y", actual, expected)


if __name__ == "__main__":
	verify()
