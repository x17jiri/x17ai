#!/usr/bin/env python3
"""Check and time the fused vocabulary projection, cross-entropy and input gradient."""

import ctypes as ct
import math
from pathlib import Path
import statistics

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent
BATCH = 512  # Bound memory used by the FP32 reference.
SCALE = 8


def check_outputs(x, weights, targets, lse, loss, dx):
	x = x.float() / SCALE
	weights = weights.float() / SCALE
	d = x.size(1)
	stats = torch.zeros(6, device=x.device, dtype=torch.float64)
	for start in range(0, len(x), BATCH):
		b = slice(start, start+BATCH)
		s = (x[b] @ weights.T) / math.sqrt(d)
		ref = s.softmax(-1) @ weights
		ref_l = s.logsumexp(-1)
		ref_loss = torch.nn.functional.cross_entropy(s, targets[b], reduction="none")
		ref_dx = (ref - weights[targets[b]]) / math.sqrt(d)

		# Each tile is rounded relative to the maximum seen through that tile.
		# Undo its scale using the full, unrounded log-sum-exp.
		tiles = s.unflatten(-1, (-1, 16))
		running = tiles.amax(-1, keepdim=True).cummax(1).values
		codes = ((tiles - running).exp() * 255).round()
		p = (codes / 255) * (running - ref_l[:, None, None]).exp()
		mixed_dx = (p.flatten(1) @ weights - weights[targets[b]]) / math.sqrt(d)

		stats[0] += (dx[b] - ref_dx).square().sum()
		stats[1] += ref.square().sum()
		stats[2] += ref_dx.square().sum()
		stats[3] = torch.maximum(stats[3], (lse[b]*math.log(2)-ref_l).abs().max())
		stats[4] = torch.maximum(stats[4], (loss[b]-ref_loss).abs().max())
		stats[5] += (dx[b] - mixed_dx).square().sum()

	err, o2, dx2, el, ece, mixed_err = stats.tolist()
	# The target term cancels, so the squared error in O is d times that in dX.
	o_error, dx_error = math.sqrt(err*d/o2), math.sqrt(err/dx2)
	print(f"max error in nats: L {el:.3g}, loss {ece:.3g}")
	print(f"relative RMS error vs FP32: O {100*o_error:.5f}%, dX {100*dx_error:.5f}%")
	print(f"dX relative RMS error vs U8 reference: {100*math.sqrt(mixed_err/dx2):.6f}%")
	assert max(el, ece) < 3e-5 and o_error < 0.02 and dx_error < 0.002
	assert math.sqrt(mixed_err/dx2) < 1e-4


def check(code):
	if code:
		raise RuntimeError(f"CUDA error {code}")


@torch.no_grad()
def main():
	torch.backends.cuda.matmul.allow_tf32 = False
	device = "cuda"
	x, = load_file(ROOT / "tmp/block_rust/vocab_x_i8.safetensors", device=device).values()
	n, d = x.shape
	assert x.dtype == torch.int8 and x.is_contiguous() and d == 2048 and n % 8 == 0
	rng = torch.Generator(device=device).manual_seed(44)
	weights = torch.randn(32768, d, generator=rng, device=device)
	weights = (weights * SCALE).round_().clamp_(-127, 127).to(torch.int8)
	data = np.fromfile(ROOT / "data/train/0000.bin", dtype="<u2", count=n+1)
	ids = torch.tensor(data[1:], device=device)
	targets = ids.long()
	assert targets.shape == (n,) and targets.max() < len(weights)
	print(f"tokens {n}, dim {d}, vocabulary {len(weights)}")

	lib = ct.CDLL(str(ROOT / "tmp/vocab.so"))
	regs, blocks = ct.c_int(), ct.c_int()
	check(lib.setup(ct.byref(regs), ct.byref(blocks)))
	print(f"{regs.value} registers/thread, {blocks.value} resident blocks/SM")
	lse = torch.empty(n, device=device)
	loss = torch.empty_like(lse)
	dx = torch.empty_like(x, dtype=torch.float32)
	stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
	ptrs = tuple(ct.c_void_p(a.data_ptr()) for a in (x, weights, ids, lse, loss, dx))

	def run():
		check(lib.run(stream, ct.c_uint(n), *ptrs))

	run()
	check_outputs(x, weights, targets, lse, loss, dx)

	for _ in range(2):
		run()
	events = [torch.cuda.Event(enable_timing=True) for _ in range(21)]
	events[0].record()
	for event in events[1:]:
		run()
		event.record()
	events[-1].synchronize()
	ms = statistics.median(a.elapsed_time(b) for a, b in zip(events, events[1:]))
	print(f"median: {ms:.3f} ms, {4*n*d*len(weights)/(1e9*ms):.2f} TOP/s")


if __name__ == "__main__":
	main()
