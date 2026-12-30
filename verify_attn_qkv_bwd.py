#!/usr/bin/env python3
"""Check joint Q and gate and packed KV projection gradients using the stored attention gradients."""

import math
from pathlib import Path

import torch

from block_utils import KV_WIDTH, MODEL_DIM, N_HEADS, N_INPUTS, Q_WIDTH, load_tensor
from verify_tensor import check_weight_gradient, load_safetensor


def verify() -> None:
	root = Path("tmp/block_rust")
	x = load_tensor("x_i8.safetensors", N_INPUTS, MODEL_DIM).float().requires_grad_()

	def projection(name, width, packed, cols):
		w = load_tensor(f"attn_{name}_weights_i8.safetensors", width, MODEL_DIM).float().requires_grad_()
		grad = load_safetensor(root / f"attn_d_{packed}_bf16.safetensors")[:, cols]
		dw = load_safetensor(root / f"attn_d_{packed}_weights_f32.safetensors")[cols]
		# The packed dKV already includes RMSNorm backward for K and positional V.
		y = (x @ w.T) / math.sqrt(MODEL_DIM)
		dx, = torch.autograd.grad(y, x, grad_outputs=grad.float(), retain_graph=True)
		# dQ and dKV peak around 94 in this fixture. Allow 1e-4 of the
		# typical dW RMS (~3) for cancellation across the 16K-token reduction.
		check_weight_gradient(f"Attention dW_{name}", dw, y, w, grad, atol=3e-4)
		return dx

	def check_dx(name, actual, expected, tolerance):
		if actual.shape != x.shape or actual.dtype != torch.bfloat16:
			raise ValueError(f"unexpected {name} shape or dtype")
		error = (actual.float() - expected).norm() / expected.norm()
		print(f"{name} relative error {error:.6g}")
		if not error < tolerance:
			raise ValueError(f"{name} exceeds BF16 rounding tolerance")

	dx_q = projection("q", Q_WIDTH, "qg", slice(Q_WIDTH))
	dx_gate = projection("gate", N_HEADS, "qg", slice(Q_WIDTH, None))
	dx_kv = projection("kv", KV_WIDTH, "kv", slice(None))
	stored_qg = load_safetensor(root / "attn_d_x_qg_bf16.safetensors")
	combined = load_safetensor(root / "attn_d_x_bf16.safetensors")
	check_dx("Attention dX from Q and gate", stored_qg, dx_q + dx_gate, 0.002)
	check_dx("Attention KV accumulation", combined, stored_qg.float() + dx_kv, 0.002)
	check_dx("Attention dX from Q, gate and KV", combined, dx_q + dx_gate + dx_kv, 0.003)


if __name__ == "__main__":
	verify()
