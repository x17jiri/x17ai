#!/usr/bin/env python3
"""Check learned-head dQ and temperature gradients through the quantized forward."""

import argparse
import math
from pathlib import Path

import torch

from block_utils import (
	FIXED_I8_SCALE, HEAD_DIM, K_I8_SCALE, L2_NORM_EPS, N_HEADS, N_INPUTS,
	N_LEARNED_HEADS, Q_WIDTH, WINDOW_SIZE,
)
from verify_tensor import load_safetensor


def online_sum(q, k, v, temperature, rows):
	# Column zero is the sink. Real key j occupies column j+1.
	cols = torch.arange(len(k), device=q.device)[None, :]
	length = rows.clamp(max=WINDOW_SIZE or N_INPUTS)
	mask = (cols > rows[:, None]) | ((cols > 0) & (cols <= (rows - length)[:, None]))
	a = (length.float() + 4).log() / math.sqrt(HEAD_DIM)
	score = ((q @ k.T) * (a[:, None] * temperature)).masked_fill(mask, -torch.inf)

	# Reproduce the 16-key online scan. Treat maximum shifts as constants
	# and use the straight-through derivative for the U8 rounding.
	tiles = score[:, 1:].reshape(len(rows), -1, 16)
	running = torch.maximum(tiles.detach().amax(2).cummax(1).values, score.detach()[:, :1])
	final = running[:, -1:]
	p = (tiles - running[:, :, None]).exp()
	p = p + ((255*p).round()/255 - p).detach()
	weights = torch.cat([
		(score[:, :1] - final).exp(),
		(p * (running - final).exp()[:, :, None]).flatten(1),
	], dim=1)
	return weights @ v


def reference(q, k, v, temperature, gate, grad, rows, g):
	u = online_sum(q, k, v, temperature, rows)
	rrms = torch.rsqrt(u.square().mean(1, keepdim=True) + L2_NORM_EPS)
	out = u * rrms * gate[:, None]
	full = torch.autograd.grad(out, (q, temperature), grad, retain_graph=True)
	# Isolate dQ from replay rounding. G already includes the gate, RMSNorm
	# projection and token scale. Only the RRMS folded into saved_m remains.
	local = torch.autograd.grad(u, (q, temperature), g * rrms.detach())
	return full, local


def check(name, actual, expected, tolerance):
	error = ((actual - expected).norm() / expected.norm()).item()
	print(f"Attention {name} relative error {error:.6g}")
	if not error < tolerance:
		raise ValueError(f"{name} exceeds {tolerance} relative error")


def check_sinks(actual, q, k, v, temperature, g, offsets):
	"""Differentiate the sink term with the same folded offset and replayed G as CUDA."""
	n, h, d = q.shape
	if actual.shape != (h + N_HEADS, d) or actual.dtype != torch.float32:
		raise ValueError("unexpected sink gradient shape or dtype")
	sk = k[0].detach().requires_grad_()
	sv = v[0].detach().requires_grad_()
	t = torch.arange(n, device=q.device).clamp(max=WINDOW_SIZE or n)
	a = (t.float() + 4).log() / math.sqrt(d)
	score = (q * sk).sum(2) * a[:, None] * temperature
	# Token 0 only sees its sink, so its score has no influence on the output.
	score = torch.cat((score[:1].detach(), score[1:]))
	w = torch.exp2(score * math.log2(math.e) - offsets.T)
	dk, dv = torch.autograd.grad(w[:, :, None] * sv, (sk, sv), g[:, :h].float())
	check("learned sink dK", actual[:h], dk, 2e-5)
	check("learned sink dV", actual[h:2*h], dv, 2e-5)
	for lag in range(N_HEADS - h):
		ref = g[:lag, h+lag].float().sum(0)
		torch.testing.assert_close(actual[2*h+lag], ref, rtol=1e-6, atol=1e-7)
	print(f"Attention checked {N_HEADS-h} positional sink gradients")


def verify(full=False):
	torch.set_default_dtype(torch.float32)
	torch.set_num_threads(min(6, torch.get_num_threads()))
	device = "cuda" if full and torch.cuda.is_available() else "cpu"
	torch.backends.cuda.matmul.allow_tf32 = False
	n, h, d = N_INPUTS, N_LEARNED_HEADS, HEAD_DIM

	def load(name, source="rust"):
		return load_safetensor(Path(f"tmp/block_{source}/{name}.safetensors")).to(device)

	q = load("q_i8").view(n, h, d).float() / FIXED_I8_SCALE
	kv = load("kv_i8")[:, :2*Q_WIDTH].reshape(n, h, 2, d)
	k = torch.cat([load("sinks_k_i8", "torch")[None], kv[:, :, 0]]).float() / K_I8_SCALE
	v = torch.cat([load("sinks_v_i8", "torch")[None, :h], kv[:, :, 1]]).float() / FIXED_I8_SCALE
	temperature = load("attn_temperature_f32", "torch").flatten()[:h]
	gate = load("attn_gate_bf16")[:, :h].float().sigmoid()
	grad = load("attn_d_a_bf16").view(n, N_HEADS, d)[:, :h].float()
	g = load("attn_g_bf16").view(n, N_HEADS, d)
	check_sinks(load("attn_d_sinks_f32"), q, k, v, temperature, g, load("attn_m_f32"))
	g = g[:, :h]
	if g.dtype != torch.bfloat16:
		raise ValueError("expected BF16 attention replay gradient")
	dq = load("attn_d_qg_bf16")[:, :Q_WIDTH]
	dt = load("attn_d_temperature_f32").flatten()
	if dq.shape != (n, Q_WIDTH) or dq.dtype != torch.bfloat16 or dt.shape != (N_HEADS,) or dt.dtype != torch.float32:
		raise ValueError("unexpected attention gradient shape or dtype")
	if dq[0].count_nonzero() or dt[h:].count_nonzero():
		raise ValueError("sink-only dQ and positional temperature gradients must be zero")
	dq = dq.view(n, h, d).float()
	# This identity checks the reduction over ALL receivers even in sampled
	# mode. The kernel uses R before rounding dQ and never divides by theta.
	check("temperature × dTemperature", temperature * dt[:h], (q * dq).sum((0, 2)), 0.02)

	if full:
		rows = torch.arange(n, device=device)
	else:
		generator = torch.Generator().manual_seed(420)
		edges = torch.tensor([0, 1, 15, 16, 63, 64, n-1])
		rows = torch.cat([edges, torch.randperm(n, generator=generator)[:256]]).unique()
	expected = torch.empty((len(rows), h, d), device=device)
	expected_dt = torch.zeros_like(temperature)
	from_g = torch.empty_like(expected)
	from_g_dt = torch.zeros_like(temperature)
	for head in range(h):
		keys, values = k[:, head].contiguous(), v[:, head].contiguous()
		for start in range(0, len(rows), 512):
			idx = rows[start:start+512]
			(ref_q, ref_dt), (local_q, local_dt) = reference(
				q[idx, head].requires_grad_(), keys, values, temperature[head].requires_grad_(),
				gate[idx, head], grad[idx, head], idx, g[idx, head].float(),
			)
			expected[start:start+len(idx), head] = ref_q
			expected_dt[head] += ref_dt
			from_g[start:start+len(idx), head] = local_q
			from_g_dt[head] += local_dt
	check("dQ from stored G", dq[rows], from_g, 0.002)
	check(f"dQ ({len(rows)} tokens, {h} heads)", dq[rows], expected, 0.006)
	if full:
		check("dTemperature from stored G", dt[:h], from_g_dt, 0.04)
		check("dTemperature", dt[:h], expected_dt, 0.10)
		flips = (dt[:h] * expected_dt < 0).count_nonzero().item()
		print(f"Attention dTemperature sign changes against autograd {flips}/{h}")


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--full", action="store_true", help="differentiate every row using CUDA when available")
	verify(parser.parse_args().full)
