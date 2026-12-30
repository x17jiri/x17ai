"""Autograd reference for a full reverse sweep with independent layer inputs."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from block_utils import F8_DTYPE, L2_NORM_EPS, MODEL_DIM, e4m3_ftz


def create_inputs(path, count, tokens):
	path.mkdir(parents=True, exist_ok=True)
	shape = (count, tokens, MODEL_DIM)
	# Exercise different key RMS values, including some well below one.
	scale = torch.linspace(0.35, 1.8, count).view(count, 1, 1)
	y = e4m3_ftz(torch.randn(shape) * scale).to(F8_DTYPE)
	q = torch.randn(count - 1, MODEL_DIM) / MODEL_DIM**0.5
	q[::3] = 0  # Uniform weights, as at initialization.
	dx = torch.randn(shape)
	dx[-1, 0].zero_()
	# Include tokens whose unscaled gradients would underflow or overflow E4M3.
	dx *= torch.exp2(torch.empty(count, tokens, 1).uniform_(-12, 10))
	# Two identical token histories with a fixed ratio between their gradients
	# check the small rows independently of the aggregate L2 error.
	y[:, 2] = y[:, 1]
	dx[:, 1] = torch.randn_like(dx[:, 1]) * 2**-12
	dx[:, 2] = dx[:, 1] * 2**22
	dx_scales = dx.square().mean(-1).sqrt() / 8
	dx = e4m3_ftz(dx / dx_scales.clamp_min(1e-30).unsqueeze(-1)).to(F8_DTYPE)
	for name, tensor in (("y", y), ("q", q), ("dx", dx), ("dx_scales", dx_scales)):
		save_file({"tensor": tensor}, path / f"{name}.safetensors")


def verify(path):
	def read(name):
		return load_file(path / f"{name}.safetensors")["tensor"]

	y = read("y").float().requires_grad_()
	q = read("q").requires_grad_()
	dx = read("dx").float() * read("dx_scales").unsqueeze(-1)
	# Differentiate ordinary softmax + RMSNorm in PyTorch independently of
	# the kernel's folded base-2 offsets and reverse traversal.
	keys = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + L2_NORM_EPS)
	assert q.shape == (len(y) - 1, MODEL_DIM)
	x = [keys[0]]  # The first receiver is just RMSNorm of the embedding.
	for i, query in enumerate(q, start=1):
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

	def unpack(name, scale_name):
		packed, scale = read(name), read(scale_name)
		assert packed.dtype == F8_DTYPE and packed.shape == y.shape
		assert scale.dtype == torch.float32 and scale.shape == y.shape[:-1]
		assert scale.isfinite().all() and (scale >= 0).all()
		rms = packed.float().square().mean(-1).sqrt()
		assert (rms[-1, 0] == 0) and (scale[-1, 0] == 0)
		assert torch.equal(rms == 0, scale == 0)
		torch.testing.assert_close(rms[scale > 0], torch.full_like(rms[scale > 0], 8), atol=0.1, rtol=0)
		assert (scale[:, 1] > 0).all()
		assert torch.equal(scale[:, 2], scale[:, 1] * 2**22)
		assert torch.equal(packed[:, 2].float(), packed[:, 1].float())
		return packed.float() * scale.unsqueeze(-1)

	actual_q = read("dq")
	assert actual_q.shape == dq.shape
	compare("dQ", actual_q, dq, 2e-5)
	# Only FFN and embedding rows overwrite the original scaled E4M3 dX.
	scratch = unpack("dy", "dy_scales")
	compare("FP8 dY", scratch[::2], dy[::2], 0.06)
	assert torch.equal(scratch[1::2], dx[1::2])
	attn = read("dy_bf16")
	assert attn.dtype == torch.bfloat16 and attn.shape == dy[1::2].shape
	assert torch.equal(attn[:, 2].float(), attn[:, 1].float() * 2**22)
	# The reference uses full-precision G for later receivers. CUDA reads E4M3 history.
	compare("BF16 attention dY", attn.float(), dy[1::2], 0.04)
	# The final receiver has zero dX for token 0. Its contribution is exact,
	# so the last attention source isolates the BF16 output rounding.
	compare("BF16 attention dY without history error", attn[-1:, 0].float(), dy[-2:-1, 0], 0.002)
	# History retains G for both branches.
	x = torch.stack(x).detach()
	g = dx - x * (dx*x).mean(-1, keepdim=True)
	torch.testing.assert_close(read("scales"), g.square().mean(-1).sqrt() / 8, atol=0, rtol=1e-5)
	compare("projected dX", unpack("history", "scales"), g, 0.03)


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--create-inputs", action="store_true")
	args = parser.parse_args()
	torch.set_default_dtype(torch.float32)
	torch.manual_seed(42)
	torch.set_num_threads(4)
	# Include an uneven split over query reduction blocks and a full-depth case.
	for count, tokens in ((7, 517), (65, 17)):
		path = Path("tmp/attnres_bwd") / str(count)
		if args.create_inputs:
			create_inputs(path, count, tokens)
		else:
			verify(path)
