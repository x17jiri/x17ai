#!/usr/bin/env python3
"""Check and time the vocabulary gradients and fused Lion update."""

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


def check_outputs(x, weights, targets, lse, loss, dx, dx_scale, dw):
	x = x.float() / SCALE
	weights = (weights.float() / SCALE).requires_grad_()
	d = x.size(1)
	mixed_dw = torch.zeros_like(dw)
	assert BATCH % 16 == 0
	stats = torch.zeros(5, device=x.device, dtype=torch.float64)
	for start in range(0, len(x), BATCH):
		b = slice(start, start+BATCH)
		# Accumulate the summed-loss reference without a full [tokens, vocab] tensor.
		with torch.enable_grad():
			xb = x[b].requires_grad_()
			s = (xb @ weights.T) / math.sqrt(d)
			ref_loss = torch.nn.functional.cross_entropy(s, targets[b], reduction="none")
			ref_loss.sum().backward()
		ref_dx = xb.grad
		ref_l = s.logsumexp(-1)

		# Each tile is rounded relative to the maximum seen through that tile.
		# Undo its scale using the full, unrounded log-sum-exp.
		tiles = s.unflatten(-1, (-1, 16))
		running = tiles.amax(-1, keepdim=True).cummax(1).values
		codes = ((tiles - running).exp() * 255).round()
		p = (codes / 255) * (running - ref_l[:, None, None]).exp()
		mixed_dx = (p.flatten(1) @ weights - weights[targets[b]]) / math.sqrt(d)
		ref_scale = mixed_dx.square().mean(-1).sqrt() / 8
		torch.testing.assert_close(dx_scale[b], ref_scale, rtol=1e-4, atol=0)
		# Match b8::f32_to_e4m3's flush-to-zero threshold.
		encoded = mixed_dx / ref_scale[:, None].clamp_min(1e-30)
		encoded = encoded.masked_fill(encoded.abs() < 31/2048, 0).to(dx.dtype).float()
		mixed_dx = encoded * ref_scale[:, None]
		actual = dx[b].float() * dx_scale[b, None]
		stats[0] += (actual - ref_dx).square().sum()
		stats[1] += ref_dx.square().sum()
		stats[2] += (actual - mixed_dx).square().sum()
		stats[3] = torch.maximum(stats[3], (lse[b]*math.log(2)-ref_l).abs().max())
		stats[4] = torch.maximum(stats[4], (loss[b]-ref_loss).abs().max())

		# dW uses the saved L, with one signed scale per word per 16 tokens.
		ds = torch.exp2(s * math.log2(math.e) - lse[b, None])
		ds[torch.arange(len(s), device=x.device), targets[b]] -= 1
		ds = ds.unflatten(0, (-1, 16))
		peak = ds.abs().amax(1, keepdim=True).clamp_min(2**-120)
		codes = (ds * (127 / peak)).round()
		rounded = (codes * (peak / 127)).flatten(0, 1)
		mixed_dw.addmm_(rounded.T, x[b], alpha=1/math.sqrt(d))

	err, dx2, mixed_err, el, ece = stats.tolist()
	dx_error, mixed_error = math.sqrt(err/dx2), math.sqrt(mixed_err/dx2)
	rms = dx.float().square().mean(dim=1).sqrt()
	torch.testing.assert_close(rms, torch.full_like(rms, 8), atol=0.1, rtol=0)
	print(f"max error in nats: L {el:.3g}, loss {ece:.3g}")
	print(f"stored dX per-token RMS: {rms.min().item():.5f} to {rms.max().item():.5f}")
	print(f"dX relative RMS error: autograd {100*dx_error:.5f}%, U8 + FP8 {100*mixed_error:.5f}%")
	assert max(el, ece) < 3e-5 and dx_error < 0.04 and mixed_error < 0.002

	ref_dw = weights.grad
	absent = torch.bincount(targets, minlength=len(weights)) == 0
	row_error = (dw - ref_dw).square().sum(1)
	row_norm = ref_dw.square().sum(1)
	dw_error = (row_error.sum() / row_norm.sum()).sqrt().item()
	absent_error = (row_error[absent].sum() / row_norm[absent].sum()).sqrt().item()
	mixed_error = ((dw - mixed_dw).norm() / mixed_dw.norm()).item()
	print(f"dW relative RMS error: autograd {100*dw_error:.5f}%, "
		f"absent words {100*absent_error:.5f}%, signed I8 reference {100*mixed_error:.6f}%")
	assert dw_error < 0.002 and absent_error < 0.003 and mixed_error < 1e-4


def check(code):
	if code:
		raise RuntimeError(f"CUDA error {code}")


def launch(lib, x, weights, ids, lse, loss, dx, dx_scale):
	stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
	ptrs = tuple(ct.c_void_p(a.data_ptr()) for a in (x, weights, ids, lse, loss, dx, dx_scale))
	check(lib.run_fp8(stream, ct.c_uint(len(x)), *ptrs))


def launch_dw(lib, x, weights, ids, lse, dw):
	stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
	ptrs = tuple(ct.c_void_p(a.data_ptr()) for a in (x, weights, ids, lse, dw))
	check(lib.run_dw(stream, ct.c_uint(len(x)), *ptrs))


def launch_lion(lib, x, weights, ids, lse, remainder, momentum, lr, beta1, beta2, decay):
	stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
	ptrs = tuple(ct.c_void_p(a.data_ptr()) for a in (x, weights, ids, lse, remainder, momentum))
	params = (ct.c_float(v) for v in (lr, beta1, beta2, decay))
	check(lib.run_lion(stream, ct.c_uint(len(x)), *ptrs, *params))


def check_lion(lib, x, weights, ids, lse, dw, remainder, momentum, params):
	# Check the actual dW from the unfused kernel, isolating optimizer rounding.
	lr, b1, b2, decay = map(np.float32, params)
	unit = 1 << 16
	ticks = SCALE * unit
	before = weights.clone()
	old_rem = remainder.clone()
	old_m = momentum.clone()
	launch_lion(lib, x, weights, ids, lse, remainder, momentum, *params)
	for start in range(0, len(weights), BATCH):
		b = slice(start, start+BATCH)
		g, m = dw[b], old_m[b].float()
		direction = (b1*m + np.float32(1-b1)*g).sign()
		master = before[b].int()*unit + old_rem[b].int()
		step = (lr*(direction*ticks + decay*master.float())).round().int()
		expected = (master - step).clamp(-127*unit, 127*unit)
		assert torch.equal(weights[b].int()*unit + remainder[b].int(), expected)
		new_m = (b2*m + np.float32(1-b2)*g).bfloat16()
		torch.testing.assert_close(momentum[b], new_m, rtol=0.008, atol=1e-12)
	print(f"Lion: {(weights != before).sum().item()} INT8 codes changed")


def check_token_scaling(lib, device):
	# All logits are zero. Opposite weight pairs cancel exactly, leaving -W[target].
	x = torch.zeros((8, 2048), device=device, dtype=torch.int8)
	w = torch.zeros((32768, 2048), device=device, dtype=torch.int8)
	for i in range(1, 8):
		w[i, (i%4)*512:(i%4+1)*512] = 1 << (i-1)
	w[8:16] = -w[:8]
	ids = torch.arange(8, device=device).to(torch.uint16)
	lse = torch.empty(8, device=device)
	dx = torch.empty_like(x, dtype=torch.float8_e4m3fn)
	dx_scale = torch.empty_like(lse)
	launch(lib, x, w, ids, lse, torch.empty_like(lse), dx, dx_scale)
	# Each nonzero row has one active warp, so its active channels must be -16 at RMS 8.
	assert torch.equal(dx.float(), -16.0 * (w[:8] != 0))
	expected = -w[:8].float() / (SCALE * math.sqrt(x.size(1)))
	torch.testing.assert_close(dx.float() * dx_scale[:, None], expected, rtol=1e-6, atol=0)
	assert dx_scale[0].item() == 0


def check_saturated_dw(lib, device):
	# All 16 tokens predict word 0 with probability one in FP32.
	x = torch.full((16, 2048), 15, device=device, dtype=torch.int8)
	w = torch.zeros((32768, 2048), device=device, dtype=torch.int8)
	w[0] = 13
	ids = torch.zeros(16, device=device, dtype=torch.uint16)
	lse = torch.empty(16, device=device)
	dx = torch.empty_like(x, dtype=torch.float8_e4m3fn)
	dx_scale = torch.empty_like(lse)
	dw = torch.empty_like(w, dtype=torch.float32)
	launch(lib, x, w, ids, lse, torch.empty_like(lse), dx, dx_scale)
	launch_dw(lib, x, w, ids, lse, dw)
	assert dx.float().abs().max().item() == 0 and dx_scale.abs().max().item() == 0
	assert dw.abs().max().item() == 0

	# Repeated mismatches should add opposite contributions to the two rows.
	ids[::2] = 32767
	launch_dw(lib, x, w, ids, lse, dw)
	expected = x[::2].float().sum(0) / (SCALE * math.sqrt(x.size(1)))
	torch.testing.assert_close(dw[0], expected)
	torch.testing.assert_close(dw[-1], -expected)
	assert dw[1:-1].abs().max().item() == 0


def check_lion_boundaries(lib, device):
	# X = 0 makes dW zero. Momentum alone moves the master one tick.
	x = torch.zeros((16, 2048), device=device, dtype=torch.int8)
	w = torch.zeros((32768, 2048), device=device, dtype=torch.int8)
	ids = torch.zeros(16, device=device, dtype=torch.uint16)
	lse = torch.full((16,), 15.0, device=device)
	r = torch.zeros_like(w, dtype=torch.int16)
	m = torch.zeros_like(w, dtype=torch.bfloat16)
	w[0, :5] = torch.tensor([0, 0, 127, -127, 2], device=device)
	r[0, :5] = torch.tensor([32767, -32768, 0, 0, 3], device=device)
	m[0, :5] = torch.tensor([-1, 1, -1, 1, 0], device=device)
	launch_lion(lib, x, w, ids, lse, r, m, 2**-19, 0.9, 0.99, 0)
	assert w[0, :5].tolist() == [1, -1, 127, -127, 2]
	assert r[0, :5].tolist() == [-32768, 32767, 0, 0, 3]


@torch.no_grad()
def main():
	torch.backends.cuda.matmul.allow_tf32 = False
	device = "cuda"
	x, = load_file(ROOT / "tmp/block_rust/vocab_x_i8.safetensors", device=device).values()
	n, d = x.shape
	assert x.dtype == torch.int8 and x.is_contiguous() and d == 2048 and n % 16 == 0
	def parameter(name):
		return load_file(ROOT / f"model/vocab/{name}.safetensors", device=device)[name]

	weights = parameter("weights")
	assert weights.shape == (32768, d) and weights.dtype == torch.int8
	data = np.fromfile(ROOT / "data/train/0000.bin", dtype="<u2", count=n+1)
	ids = torch.tensor(data[1:], device=device)
	targets = ids.long()
	assert targets.shape == (n,) and targets.max() < len(weights)
	print(f"tokens {n}, dim {d}, vocabulary {len(weights)}")

	lib = ct.CDLL(str(ROOT / "tmp/vocab.so"))
	regs, blocks = ct.c_int(), ct.c_int()
	for name, setup in (("forward + dX", lib.setup), ("dW", lib.setup_dw), ("dW + Lion", lib.setup_lion)):
		check(setup(ct.byref(regs), ct.byref(blocks)))
		print(f"{name}: {regs.value} registers/thread, {blocks.value} resident blocks/SM")
	check_token_scaling(lib, device)
	check_saturated_dw(lib, device)
	check_lion_boundaries(lib, device)
	lse = torch.empty(n, device=device)
	loss = torch.empty_like(lse)
	dx = torch.empty_like(x, dtype=torch.float8_e4m3fn)
	dx_scale = torch.empty_like(lse)
	dw = torch.empty_like(weights, dtype=torch.float32)

	def run():
		launch(lib, x, weights, ids, lse, loss, dx, dx_scale)

	def run_dw():
		launch_dw(lib, x, weights, ids, lse, dw)

	run()
	run_dw()
	rust_loss, = load_file(ROOT / "tmp/block_rust/vocab_loss_f32.safetensors", device=device).values()
	torch.testing.assert_close(loss, rust_loss, rtol=0, atol=3e-6)
	print(f"Rust graph mean loss {rust_loss.mean().item():.6f} nats")
	check_outputs(x, weights, targets, lse, loss, dx, dx_scale, dw)

	ops = 4*n*d*len(weights)
	benchmark("forward + dX", run, ops)
	benchmark("dW", run_dw, ops)

	# Every update changes the weights used to compute L on the next step.
	remainder = parameter("remainder")
	momentum = parameter("momentum")
	assert remainder.shape == weights.shape and remainder.dtype == torch.int16
	assert momentum.shape == weights.shape and momentum.dtype == torch.bfloat16
	params = (1e-4, 0.9, 0.99, 0.1)
	for _ in range(3):
		run()
		run_dw()
		check_lion(lib, x, weights, ids, lse, dw, remainder, momentum, params)
	del dw

	def run_lion():
		launch_lion(lib, x, weights, ids, lse, remainder, momentum, *params)

	# Refresh L with the updated weights outside the timed interval.
	benchmark("dW + Lion", run_lion, ops, prepare=run)


def benchmark(name, run, ops, prepare=None):
	for _ in range(2):
		if prepare:
			prepare()
		run()
	events = []
	for _ in range(20):
		if prepare:
			prepare()
		a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
		a.record()
		run()
		b.record()
		events.append((a, b))
	events[-1][1].synchronize()
	ms = statistics.median(a.elapsed_time(b) for a, b in events)
	print(f"{name} median: {ms:.3f} ms, {ops/(1e9*ms):.2f} TOP/s")


if __name__ == "__main__":
	main()
