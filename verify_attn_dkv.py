#!/usr/bin/env python3
"""Check packed BF16 KV projection gradients, including the positional suffix."""

import argparse
import math
from pathlib import Path

import torch

from block_utils import (
	FIXED_I8_SCALE, HEAD_DIM, K_I8_SCALE, KV_WIDTH, L2_NORM_EPS,
	MODEL_DIM, N_HEADS, N_INPUTS, N_LEARNED_HEADS, N_POSITIONAL_HEADS, Q_WIDTH, WINDOW_SIZE,
)
from verify_attn_dq import check, online_sum
from verify_tensor import ffn_grad_scale, load_safetensor


def rms_backward(z, dy):
	# Differentiate the original projection in FP32, before its INT8 rounding.
	z = z.requires_grad_()
	y = torch.nn.functional.rms_norm(z, (HEAD_DIM,), eps=L2_NORM_EPS)
	return torch.autograd.grad(y, z, dy)[0]


def verify(full=False):
	torch.set_default_dtype(torch.float32)
	torch.set_num_threads(min(6, torch.get_num_threads()))
	torch.backends.cuda.matmul.allow_tf32 = False
	device = "cuda" if full and torch.cuda.is_available() else "cpu"
	n, h, d = N_INPUTS, N_LEARNED_HEADS, HEAD_DIM

	def load(name, source="rust"):
		return load_safetensor(Path(f"tmp/block_{source}/{name}.safetensors")).to(device)

	def pairs(x):
		return x[:, :2*Q_WIDTH].reshape(len(x), h, 2, d)

	dkv = load("attn_d_kv_bf16")
	if dkv.dtype != torch.bfloat16 or dkv.shape != (n, KV_WIDTH) or not dkv.isfinite().all():
		raise ValueError("expected finite BF16 gradients in the packed KV layout")
	if pairs(dkv)[-1].count_nonzero():
		raise ValueError("the last learned source has no strictly later receiver")

	q = load("q_i8").view(n, h, d).float() / FIXED_I8_SCALE
	kv = pairs(load("kv_i8"))
	theta = load("attn_temperature_f32", "torch").flatten()
	x = load("x_i8", "torch").float() / FIXED_I8_SCALE
	w = load("attn_kv_weights_i8", "torch").float() / FIXED_I8_SCALE
	g = load("attn_g_bf16").view(n, N_HEADS, d).float()
	tokens = torch.arange(n, device=device)
	if full:
		sources = tokens
		sk = load("sinks_k_i8", "torch").float() / K_I8_SCALE
		sv = load("sinks_v_i8", "torch").float() / FIXED_I8_SCALE
		gate = load("attn_gate_bf16").float().sigmoid()
		da = load("attn_d_a_f8").view(n, N_HEADS, d).float()
		da *= ffn_grad_scale(n).to(device)[:, :, None]
	else:
		# Sample sources, but differentiate through every receiver of each one.
		edges = torch.tensor([0, 1, 15, 16, 63, 64, n-2, n-1])
		sources = torch.cat([edges, torch.randperm(n, generator=torch.Generator().manual_seed(420))[:128]]).unique()
		m = load("attn_m_f32")
		length = tokens.clamp(max=WINDOW_SIZE or n)
		beta = (length.float() + 4).log() / math.sqrt(d)
		distance = tokens[:, None] - sources[None, :]
		mask = (distance <= 0) | (distance > (WINDOW_SIZE or n))

	xs = x[sources]
	target = torch.empty((len(sources), h, 2, d), device=device)
	for head in range(h):
		k = (kv[sources, head, 0].float() / K_I8_SCALE).requires_grad_()
		v = (kv[sources, head, 1].float() / FIXED_I8_SCALE).requires_grad_()
		if full:
			# Replay the running-max U8 forward with the sink and gate.
			dk, dv = torch.zeros_like(k), torch.zeros_like(v)
			for start in range(0, n, 512):
				end = min(start + 512, n)
				rows = tokens[start:end]
				key = torch.cat((sk[head:head+1], k[:end]))
				value = torch.cat((sv[head:head+1], v[:end]))
				u = online_sum(q[rows, head], key, value, theta[head], rows)
				out = torch.nn.functional.rms_norm(u, (d,), eps=L2_NORM_EPS) * gate[rows, head, None]
				a, b = torch.autograd.grad(out, (key, value), da[rows, head])
				dk[:end] += a[1:]
				dv[:end] += b[1:]
		else:
			score = (q[:, head] @ k.T) * (theta[head] * beta[:, None])
			weights = (score.masked_fill(mask, -torch.inf) * math.log2(math.e) - m[head, :, None]).exp2()
			dk, dv = torch.autograd.grad(weights @ v, (k, v), g[:, head])
		z = xs @ w[2*head*d:(2*head+1)*d].T / math.sqrt(MODEL_DIM)
		target[:, head, 0] = rms_backward(z, dk)
		target[:, head, 1] = dv

	actual = pairs(dkv[sources]).float()
	check("dK after projection RMSNorm", actual[:, :, 0], target[:, :, 0], 0.025)
	check("learned dV", actual[:, :, 1], target[:, :, 1], 0.02 if full else 0.004)

	# Prefix receivers read sink V. They cannot contribute to a projected token.
	for lag in range(N_POSITIONAL_HEADS):
		col = 2*Q_WIDTH + lag*d
		src = dkv[:, col:col+d].float()
		if lag and src[-lag:].count_nonzero():
			raise ValueError(f"nonzero positional dV beyond the last receiver for lag {lag}")
		dv = torch.zeros_like(src)
		dv[:n-lag] = da[lag:, h+lag] * gate[lag:, h+lag, None] if full else g[lag:, h+lag]
		z = x @ w[col:col+d].T / math.sqrt(MODEL_DIM)
		check(f"positional dV lag {lag}", src, rms_backward(z, dv), 0.01)


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--full", action="store_true", help="differentiate every source through the online U8 forward")
	verify(parser.parse_args().full)
