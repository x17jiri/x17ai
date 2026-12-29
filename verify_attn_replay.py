#!/usr/bin/env python3
"""Verify the replayed INT8 heads and both gradients of the attention epilogue."""

from pathlib import Path

import torch

from block_utils import ATTN_WIDTH, F8_DTYPE, HEAD_DIM, N_HEADS, N_INPUTS, N_LEARNED_HEADS
from verify_tensor import ffn_grad_scale, load_safetensor


def verify() -> None:
	root = Path("tmp/block_rust")

	def load(name, width, dtype):
		t = load_safetensor(root / f"{name}.safetensors")
		if t.shape != (N_INPUTS, width) or t.dtype != dtype:
			raise ValueError(f"unexpected {name} shape or dtype")
		return t

	a = load("attn_out_i8", ATTN_WIDTH, torch.int8)
	replay = load("attn_replay_i8", ATTN_WIDTH, torch.int8)
	torch.testing.assert_close(replay, a, rtol=0, atol=0)
	print(f"Attention replay A: {a.numel()} exact INT8 matches")

	shape = (N_INPUTS, N_HEADS, HEAD_DIM)
	da = load("attn_d_a_f8", ATTN_WIDTH, F8_DTYPE).view(shape)
	logits = load("attn_gate_bf16", N_HEADS, torch.bfloat16)
	g = load("attn_g_f16", ATTN_WIDTH, torch.float16).view(shape)
	dz = load("attn_d_gate_f32", N_HEADS, torch.float32)
	scale = ffn_grad_scale(N_INPUTS)
	h = torch.from_file("tmp/block_torch/attn_norm_f32.bin", size=a.numel(), dtype=torch.float32).view(shape)
	# H is the independent PyTorch forward result before sigmoid and INT8 rounding.
	# Applying RMSNorm at H gives the projection in G. The original reciprocal
	# RMS is folded into saved_m and enters later through the attention weights.
	l = N_LEARNED_HEADS
	branches = {"learned": slice(0, l)}
	if l < N_HEADS:
		branches["positional"] = slice(l, N_HEADS)
	stats = {}
	for start in range(0, N_INPUTS, 512):
		rows = slice(start, start + 512)
		x = h[rows].requires_grad_()
		z = logits[rows].float().requires_grad_()
		values = torch.cat((torch.nn.functional.rms_norm(x[:, :l], (HEAD_DIM,), eps=1e-20), x[:, l:]), dim=1)
		out = values * z.sigmoid().unsqueeze(-1)
		grad = da[rows].float()
		ref_g, ref_dz = torch.autograd.grad(out, (x, z), grad)
		# The dQ and dKV kernels decode G using this same scale.
		ref_dz *= scale[rows]
		for branch, heads in branches.items():
			for name, actual, expected in (("G", g[rows], ref_g), ("dz", dz[rows], ref_dz)):
				target = expected[:, heads]
				diff = actual[:, heads].float() - target
				key = (branch, name)
				error, norm = stats.get(key, (0.0, 0.0))
				stats[key] = error + diff.square().sum().item(), norm + target.square().sum().item()
	# The fixture sets the first token's gradient and decode scale to zero.
	if g[0].count_nonzero() or dz[0].count_nonzero():
		raise ValueError("the zero-gradient token must produce zero G and dz")
	for (branch, name), (error, norm) in stats.items():
		relative = (error / norm) ** 0.5
		print(f"Attention replay {branch} {name} relative error {relative:.6g}")
		if not relative < (0.0005 if name == "G" else 0.001):
			raise ValueError(f"unexpected {branch} {name} error")


if __name__ == "__main__":
	verify()
