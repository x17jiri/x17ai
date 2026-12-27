"""Autograd reference for a full reverse sweep with independent layer inputs."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from block_utils import FIXED_I8_SCALE, F8_DTYPE, L2_NORM_EPS, MODEL_DIM, e4m3_ftz


def create_inputs(path, count, tokens):
	path.mkdir(parents=True, exist_ok=True)
	shape = (count, tokens, MODEL_DIM)
	# Exercise different key RMS values, including some well below one.
	scale = torch.linspace(0.35, 1.8, count).view(count, 1, 1)
	y = (torch.randn(shape) * scale * FIXED_I8_SCALE).round().clamp(-127, 127).to(torch.int8)
	q = torch.randn(count, MODEL_DIM) / MODEL_DIM**0.5
	q[1::3] = 0  # Uniform weights, as at initialization.
	dx = torch.randn(shape)
	dx[-1, 0].zero_()
	dx = e4m3_ftz(dx).to(F8_DTYPE)
	for name, tensor in (("y", y), ("q", q), ("dx", dx)):
		save_file({"tensor": tensor}, path / f"{name}.safetensors")


def verify(path):
	def read(name):
		return load_file(path / f"{name}.safetensors")["tensor"]

	y = (read("y").float() / FIXED_I8_SCALE).requires_grad_()
	q = read("q").requires_grad_()
	dx = read("dx").float()
	# Differentiate ordinary softmax + RMSNorm in PyTorch independently of
	# the kernel's folded base-2 offsets and reverse traversal.
	keys = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + L2_NORM_EPS)
	x = []
	for i, query in enumerate(q):
		logits = (keys[:i+1] * query).sum(-1)
		mix = (logits.softmax(0).unsqueeze(-1) * y[:i+1]).sum(0)
		x.append(mix * torch.rsqrt(mix.square().mean(-1, keepdim=True) + L2_NORM_EPS))
	dy, dq = torch.autograd.grad(torch.stack(x), (y, q), dx)

	def compare(name, actual, reference, tolerance):
		diff = (actual - reference).flatten(1).norm(dim=1)
		error = (diff / reference.flatten(1).norm(dim=1)).max().item()
		print(f"{path.name} {name} worst per-row relative L2 error {error:.6g}")
		if not error < tolerance:
			raise ValueError(f"{name} exceeds {tolerance}")

	actual_q = read("dq")
	assert torch.count_nonzero(actual_q[0]) == 0
	compare("dQ", actual_q[1:], dq[1:], 2e-5)
	compare("dY", read("dy").float(), dy, 0.06)
	# History now holds the projected gradients in the original byte storage.
	x = torch.stack(x).detach()
	g = dx - x * (dx*x).mean(-1, keepdim=True)
	compare("projected dX", read("history") * read("scales").unsqueeze(-1), g, 0.011)


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--create-inputs", action="store_true")
	args = parser.parse_args()
	torch.set_default_dtype(torch.float32)
	torch.manual_seed(42)
	torch.set_num_threads(4)
	# Include an uneven split over query reduction blocks and a full-depth case.
	for count, tokens in ((7, 517), (65, 3)):
		path = Path("tmp/attnres_bwd") / str(count)
		if args.create_inputs:
			create_inputs(path, count, tokens)
		else:
			verify(path)
