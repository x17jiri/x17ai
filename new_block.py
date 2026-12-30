#!/usr/bin/env python3

import argparse
import math

import torch

from block_utils import *

#---------------------------------------------------------------------------------------------------

PROB_SCALE = 255.0  # Matches AttnForward::PROB_SCALE in cuda/attn_fwd_i8.cuh.

def quantize(a, scale=FIXED_I8_SCALE):
	return torch.clamp(torch.round(a * scale), -127.0, +127.0) / scale

def quantize_prob_u8(p: torch.Tensor) -> torch.Tensor:
	# After subtracting the row maximum, exp(score) is already in [0, 1].
	return torch.round(p * PROB_SCALE) / PROB_SCALE

def quantize_i8_codes(a: torch.Tensor, scale: float = FIXED_I8_SCALE) -> torch.Tensor:
	return torch.clamp(torch.round(a * scale), -127.0, +127.0).to(torch.int32)

def quantize_e4m3(a):
	return e4m3_ftz(a).to(F8_DTYPE).to(my_dtype)

def new_randn(*shape, generator):
	return torch.randn(shape, generator=generator)

def new_ones(*shape):
	return torch.full(shape, 1.0)

def create_inputs() -> None:
	generator = torch.Generator(device=my_device)
	generator.manual_seed(42)

	x = new_randn(N_INPUTS, MODEL_DIM, generator=generator)

	sinks_k, _ = rms_norm(new_randn(N_HEADS, HEAD_DIM, generator=generator))
	sinks_v, _ = rms_norm(new_randn(N_HEADS, HEAD_DIM, generator=generator))

	attn_temperature = new_ones(N_HEADS, 1)

	TEST = True
	if TEST:
		attn_temperature = 0.5 + torch.rand((N_HEADS, 1), generator=generator)

	attn_q_weights = new_randn(N_HEADS*HEAD_DIM, MODEL_DIM, generator=generator)
	attn_kv_weights = new_randn(N_HEADS, 2, HEAD_DIM, MODEL_DIM, generator=generator)
	attn_y_weights = new_randn(MODEL_DIM, ATTN_WIDTH, generator=generator)

	# Draw all heads before slicing to keep the same seed-42 weights across layouts.
	sinks_k = sinks_k[:N_LEARNED_HEADS]
	attn_temperature[N_LEARNED_HEADS:] = 0.0
	attn_q_weights = attn_q_weights[:Q_WIDTH]
	attn_k_weights = attn_kv_weights[:N_LEARNED_HEADS, 0]
	attn_v_weights = attn_kv_weights[:, 1]
	attn_kv_weights = torch.cat((
		attn_kv_weights[:N_LEARNED_HEADS].reshape(2*Q_WIDTH, MODEL_DIM),
		attn_v_weights[N_LEARNED_HEADS:].reshape(ATTN_WIDTH - Q_WIDTH, MODEL_DIM),
	))

	ffn_f_weights = new_randn(2*F_WIDTH, MODEL_DIM, generator=generator)
	ffn_y_weights = new_randn(MODEL_DIM, F_WIDTH, generator=generator)

	store_tensor(x, "x_f32.bin", expected_variance=1.0)
	# History slot zero is E4M3. Isolated projections start after AttnRes and take INT8.
	store_tensor(x, "x_f8.safetensors")
	store_tensor(x, "x_i8.bin")
	store_tensor(x, "x_i8.safetensors")
	store_tensor(sinks_k, "sinks_k_f32.bin", expected_variance=1.0)
	store_tensor(sinks_k, "sinks_k_i8.bin")
	store_tensor(sinks_k, "sinks_k_i8.safetensors")
	store_tensor(sinks_v, "sinks_v_f32.bin", expected_variance=1.0)
	store_tensor(sinks_v, "sinks_v_i8.bin")
	store_tensor(sinks_v, "sinks_v_i8.safetensors")
	store_tensor(attn_temperature, "attn_temperature_f32.bin", expected_variance=0.0)
	store_tensor(attn_temperature, "attn_temperature_f32.safetensors")
	store_tensor(attn_q_weights, "attn_q_weights_f32.bin", expected_variance=1.0)
	store_tensor(attn_q_weights, "attn_q_weights_i8.bin")
	store_tensor(attn_q_weights, "attn_q_weights_i8.safetensors")
	# A separate RNG preserves the ungated fixtures for precision comparisons.
	gate_rng = torch.Generator(device=my_device).manual_seed(45)
	gate_weights = new_randn(N_HEADS, MODEL_DIM, generator=gate_rng)
	store_tensor(gate_weights, "attn_gate_weights_i8.bin")
	store_tensor(gate_weights, "attn_gate_weights_i8.safetensors")
	store_tensor(attn_k_weights, "attn_k_weights_f32.bin", expected_variance=1.0)
	store_tensor(attn_v_weights, "attn_v_weights_f32.bin", expected_variance=1.0)
	store_tensor(attn_kv_weights, "attn_kv_weights_f32.bin", expected_variance=1.0)
	store_tensor(attn_kv_weights, "attn_kv_weights_i8.bin")
	store_tensor(attn_kv_weights, "attn_kv_weights_i8.safetensors")
	store_tensor(attn_y_weights, "attn_y_weights_f32.bin", expected_variance=1.0)
	store_tensor(attn_y_weights, "attn_y_weights_i8.bin")
	store_tensor(attn_y_weights, "attn_y_weights_i8.safetensors")
	store_tensor(ffn_f_weights, "ffn_f_weights_f32.bin", expected_variance=1.0)
	store_tensor(ffn_f_weights, "ffn_f_weights_i8.bin")
	store_tensor(ffn_f_weights, "ffn_f_weights_i8.safetensors")
	store_tensor(ffn_y_weights, "ffn_y_weights_f32.bin", expected_variance=1.0)
	store_tensor(ffn_y_weights, "ffn_y_weights_i8.bin")
	store_tensor(ffn_y_weights, "ffn_y_weights_i8.safetensors")
	create_ffn_gradient()

def create_ffn_gradient() -> None:
	# Match AttnRes storage with different magnitudes even for adjacent tokens.
	rng = torch.Generator(device=my_device).manual_seed(46)
	dy = new_randn(N_INPUTS, MODEL_DIM, generator=rng).float()
	dy *= 8 * torch.rsqrt(dy.square().mean(-1, keepdim=True))
	scale = torch.empty(N_INPUTS, dtype=torch.float32).uniform_(-13, -2, generator=rng).exp2()
	dy[0].zero_()
	scale[0] = 0
	store_tensor(dy * scale[:, None], "attn_d_y_bf16.safetensors")
	store_tensor(dy, "ffn_d_y_f8.safetensors")
	store_tensor(scale, "ffn_d_y_scale_f32.safetensors")

def rms_norm(tensor: torch.Tensor, eps: float = L2_NORM_EPS) -> tuple[torch.Tensor, torch.Tensor]:
	rrms = torch.rsqrt(torch.mean(tensor * tensor, dim=-1, keepdim=True) + eps)
	return tensor * rrms, rrms

def gelu(x: torch.Tensor) -> torch.Tensor:
	ck = math.sqrt(2.0 / math.pi)
	ck3 = 0.044715 * ck
	y = ck3 * x * x * x + ck * x
	return 0.5 * x * torch.tanh(y) + 0.5 * x

def geglu(x: torch.Tensor) -> torch.Tensor:
	gate = x[..., 0::2]
	lin = x[..., 1::2]
	return gelu(gate) * lin

def exp4(x):
	return torch.exp2(2.0 * x)

def log4(x):
	return torch.log2(x) / 2.0

def sigmoid_base4(x: torch.Tensor) -> torch.Tensor:
	return torch.reciprocal(1.0 + exp4(-x))

def softplus_base4(x: torch.Tensor) -> torch.Tensor:
	return log4(1.0 + exp4(x))

def gated_residual(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
	assert y.shape[-1] == 2 * x.shape[-1]
	gate = y[..., 0::2]
	old_weight = sigmoid_base4(-gate)
	new_weight = softplus_base4(gate)
	output = y[..., 1::2]
	return old_weight * x + new_weight * output

def store_cached_safetensors(bin_name: str, safetensors_name: str, rows: int, cols: int) -> None:
	if not tensor_path(bin_name).exists():
		return
	store_tensor(load_tensor(bin_name, rows, cols), safetensors_name)

#---------------------------------------------------------------------------------------------------

def ffn_f_projection(x: torch.Tensor, f_weights: torch.Tensor) -> torch.Tensor:
	return (
		torch.matmul(x, f_weights.transpose(0, 1))
		* torch.rsqrt(torch.tensor(float(MODEL_DIM), dtype=x.dtype, device=x.device))
	)

def ffn_y_projection(f_f8: torch.Tensor, y_weights: torch.Tensor) -> torch.Tensor:
	return (
		torch.matmul(f_f8, y_weights.transpose(0, 1))
		* torch.rsqrt(torch.tensor(float(F_WIDTH), dtype=f_f8.dtype, device=f_f8.device))
		* GELU_VAR_FIX
	)

def run_ffn() -> None:
	x = load_tensor("x_i8.bin", N_INPUTS, MODEL_DIM)
	f_weights = load_tensor("ffn_f_weights_i8.bin", 2*F_WIDTH, MODEL_DIM)
	y_weights = load_tensor("ffn_y_weights_i8.bin", MODEL_DIM, F_WIDTH)

	f_pregate = ffn_f_projection(x, f_weights)
	f = geglu(f_pregate)

	f_f8 = quantize_e4m3(f)
	y = ffn_y_projection(f_f8, y_weights)

	store_tensor(f_pregate, "ffn_f_pregate_bf16.bin", expected_variance=1.0)
	store_tensor(f_pregate, "ffn_f_pregate_i8.bin")
	store_tensor(f, "ffn_f_bf16.bin", expected_variance=1.0 / GELU_VAR_FIX_2)
	store_tensor(f_f8, "ffn_f_f8.bin")
	store_tensor(f_f8, "ffn_f_f8.safetensors")
	store_tensor(y, "ffn_y_bf16.bin")
	store_tensor(y, "ffn_y_f8.bin")
	store_tensor(y, "ffn_y_f8.safetensors")

#---------------------------------------------------------------------------------------------------

def ssmax_n(seq_len, window_size=0):
	"""Compute SSMax scale factor n for each query position.

	n[i] = min(window_size, i) + (1 + e_approx)

	where:
	  i           = number of real tokens visible (causal: tokens 0..i-1)
	  window_size = caps the visible count when sliding window is enabled
	  e_approx    = integer approximation of e used by the CUDA kernel
	  1           = accounts for the sink token

	When window_size == 0 (disabled), min is a no-op: n[i] = i + 1 + e_approx.
	"""
	E_APPROX_PLUS_1 = 4.0
	visible_real_tokens = torch.arange(seq_len, dtype=my_dtype)
	if window_size > 0:
		n = torch.clamp(visible_real_tokens, max=float(window_size)) + E_APPROX_PLUS_1
	else:
		n = visible_real_tokens + E_APPROX_PLUS_1
	return n.unsqueeze(1)

def attn_one_head(
	q: torch.Tensor,
	k: torch.Tensor,
	v: torch.Tensor,
	sink_k: torch.Tensor,
	sink_v: torch.Tensor,
	temperature_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
	seq_len = q.shape[0]
	QK_DIM = q.shape[1]

	k = torch.cat((sink_k.unsqueeze(0), k), dim=0)
	v = torch.cat((sink_v.unsqueeze(0), v), dim=0)
	temperature = torch.log(ssmax_n(seq_len, WINDOW_SIZE)) * temperature_scale / math.sqrt(QK_DIM)
	# Bound the reference workspace and visit only the causal prefix.
	outputs, offsets, maxima, bare_maxima = [], [], [], []
	for start in range(0, seq_len, 256):
		end = min(start + 256, seq_len)
		rows = torch.arange(start, end)[:, None]
		cols = torch.arange(end)
		mask = cols >= rows
		if WINDOW_SIZE:
			mask |= cols < rows - WINDOW_SIZE
		# Column zero is the sink. Q and K are already decoded fixed-point values.
		s = q[start:end] @ k[:end+1].T
		bare = s[:, 1:].masked_fill(mask, -torch.inf).amax(1)
		bare = torch.maximum(bare, s[:, 0])
		bare_maxima.append((bare * (FIXED_I8_SCALE * K_I8_SCALE)).int())
		s *= temperature[start:end]
		s[:, 1:].masked_fill_(mask, -torch.inf)

		# Each real-token tile rounds against the maximum seen through that
		# tile. Rescale its rounded weights to the final maximum for one matmul.
		real = s[:, 1:]
		if end % 16:
			real = torch.nn.functional.pad(real, (0, 16 - end % 16), value=-torch.inf)
		tiles = real.unflatten(1, (-1, 16))
		running = torch.maximum(tiles.amax(2).cummax(1).values, s[:, :1])
		maximum = running[:, -1:]
		p = quantize_prob_u8((tiles - running[:, :, None]).exp())
		p *= (running - maximum).exp()[:, :, None]
		a = p.flatten(1)[:, :end] @ v[1:end+1] + (s[:, :1] - maximum).exp() * v[:1]
		o, rrms = rms_norm(a)
		outputs.append(o)
		maxima.append(maximum.squeeze(1) * math.log2(math.e))
		offsets.append(maxima[-1] - rrms.squeeze(1).log2())

	return torch.cat(outputs), torch.cat(offsets), torch.cat(maxima), torch.cat(bare_maxima)

def positional_values(v: torch.Tensor, sinks_v: torch.Tensor) -> torch.Tensor:
	"""Copy V at each head's lag, falling back to that head's sink before row zero."""
	out = torch.empty_like(v)
	for lag in range(v.shape[1]):
		out[:lag, lag] = sinks_v[lag]
		out[lag:, lag] = v[:max(0, v.shape[0] - lag), lag]
	return out

def attn(
	q: torch.Tensor,
	k: torch.Tensor,
	v: torch.Tensor,
	sinks_k: torch.Tensor,
	sinks_v: torch.Tensor,
	attn_temperature: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
	_, n_heads, _ = q.shape
	head_results = [
		attn_one_head(
			q[:, h, :],
			k[:, h, :],
			v[:, h, :],
			sinks_k[h, :],
			sinks_v[h, :],
			attn_temperature[h, 0],
		)
		for h in range(n_heads)
	]
	out = torch.stack([head_out for head_out, _, _, _ in head_results], dim=1)
	if v.shape[1] > n_heads:
		fixed = positional_values(v[:, n_heads:], sinks_v[n_heads:])
		out = torch.cat((out, fixed), dim=1)
	offsets = torch.stack([head_m for _, head_m, _, _ in head_results], dim=1)
	max_values = torch.stack([head_max for _, _, head_max, _ in head_results], dim=1)
	bare_max_values = torch.stack([head_max_i32 for _, _, _, head_max_i32 in head_results], dim=1)
	return out, offsets, max_values, bare_max_values

def pack_kv(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
	pairs = torch.stack((k, v[:, :k.shape[1]]), dim=2)
	return torch.cat((pairs.flatten(1), v[:, k.shape[1]:].flatten(1)), dim=1)

def attn_y_projection(a: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
	return (a @ weights.T) / math.sqrt(ATTN_WIDTH)

def run_attn(run_full_attention: bool) -> None:
	x = load_tensor("x_i8.bin", N_INPUTS, MODEL_DIM)
	sinks_k = load_tensor("sinks_k_i8.bin", N_LEARNED_HEADS, HEAD_DIM)
	sinks_v = load_tensor("sinks_v_i8.bin", N_HEADS, HEAD_DIM)
	attn_temperature = load_tensor("attn_temperature_f32.bin", N_HEADS, 1)
	q_weights = load_tensor("attn_q_weights_i8.bin", Q_WIDTH, MODEL_DIM)
	gate_weights = load_tensor("attn_gate_weights_i8.bin", N_HEADS, MODEL_DIM)
	kv_weights = load_tensor("attn_kv_weights_i8.bin", KV_WIDTH, MODEL_DIM)
	y_weights = load_tensor("attn_y_weights_i8.bin", MODEL_DIM, ATTN_WIDTH)

	scale = torch.rsqrt(torch.tensor(float(MODEL_DIM)))
	q = torch.matmul(x, q_weights.transpose(0, 1)) * scale
	logits = ((x @ gate_weights.T) * scale).float().bfloat16()
	store_tensor(logits, "attn_gate_bf16.bin")
	store_tensor(logits, "attn_gate_bf16.safetensors")
	kv = torch.matmul(x, kv_weights.transpose(0, 1))

	q = q.reshape(N_INPUTS, N_LEARNED_HEADS, HEAD_DIM)

	pairs = kv[:, :2*Q_WIDTH].reshape(N_INPUTS, N_LEARNED_HEADS, 2, HEAD_DIM)
	# The writer adds epsilon to the sum of squares of raw INT32 dots.
	# These dots have already been decoded by FIXED_I8_SCALE² in PyTorch.
	projection_eps = L2_NORM_EPS / (HEAD_DIM * FIXED_I8_SCALE ** 4)
	k, k_rrms = rms_norm(pairs[:, :, 0], projection_eps)
	# Cache the multipliers from raw INT32 dots to normalized INT8 codes.
	k_rrms *= K_I8_SCALE / (FIXED_I8_SCALE ** 2)
	fixed_v = kv[:, 2*Q_WIDTH:].reshape(N_INPUTS, N_POSITIONAL_HEADS, HEAD_DIM)
	fixed_v, v_rrms = rms_norm(fixed_v, projection_eps)
	v_rrms *= ATTN_OUT_I8_SCALE / (FIXED_I8_SCALE ** 2)
	kv_rrms = torch.cat((k_rrms, v_rrms), dim=1)
	v = torch.cat((pairs[:, :, 1] * scale, fixed_v), dim=1)
	del pairs, fixed_v, kv

	q_i8 = quantize(q)
	k_i8 = quantize(k, K_I8_SCALE)
	v_i8 = torch.cat((quantize(v[:, :N_LEARNED_HEADS]),
		quantize(v[:, N_LEARNED_HEADS:], ATTN_OUT_I8_SCALE)), dim=1)

	if run_full_attention:
		attn_out, attn_m, attn_maxes, attn_maxes_i32 = attn(q_i8, k_i8, v_i8, sinks_k, sinks_v, attn_temperature)
		# Include the positional heads and sink fallbacks, using the receiving token's gate.
		store_tensor(attn_out, "attn_norm_f32.bin", expected_variance=1.0)
		attn_out = attn_out * logits.double().sigmoid().unsqueeze(-1)
		attn_out_i8 = quantize(attn_out.flatten(1), ATTN_OUT_I8_SCALE)

	store_tensor(q, "q_f32.bin", expected_variance=1.0)
	store_tensor(q_i8, "q_i8.bin")
	store_tensor(q_i8, "q_i8.safetensors")
	store_tensor(k, "k_f32.bin", expected_variance=1.0)
	store_tensor(k_i8, "k_i8.bin")
	store_tensor(kv_rrms.squeeze(-1), "kv_rrms_f32.bin")
	store_tensor(kv_rrms.squeeze(-1), "kv_rrms_f32.safetensors")
	store_tensor(v, "v_f32.bin", expected_variance=1.0)
	store_tensor(v_i8, "v_i8.bin")
	store_tensor(pack_kv(k, v), "kv_f32.bin", expected_variance=1.0)
	kv_i8 = pack_kv(k_i8, v_i8)
	store_tensor(kv_i8, "kv_i8.bin")
	store_tensor(kv_i8, "kv_i8.safetensors")
	if run_full_attention:
		store_tensor(attn_maxes.transpose(0, 1), "attn_maxes_f32.bin")
		store_i32_tensor(attn_maxes_i32.transpose(0, 1), "attn_maxes_i32.bin")
		store_tensor(attn_m.transpose(0, 1), "attn_m_f32.bin")
		store_tensor(attn_m.transpose(0, 1), "attn_m_f32.safetensors")
		store_tensor(attn_out, "attn_out_f32.bin")
		store_tensor(attn_out_i8, "attn_out_i8.bin")
		store_tensor(attn_out_i8, "attn_out_i8.safetensors")
	else:
		store_cached_safetensors("attn_out_i8.bin", "attn_out_i8.safetensors", N_INPUTS, ATTN_WIDTH)
		store_cached_safetensors("attn_m_f32.bin", "attn_m_f32.safetensors", N_LEARNED_HEADS, N_INPUTS)
		if not tensor_path("attn_out_i8.bin").exists():
			return
		attn_out_i8 = load_tensor("attn_out_i8.bin", N_INPUTS, ATTN_WIDTH)

	attn_y = attn_y_projection(attn_out_i8, y_weights)
	store_tensor(attn_y, "attn_y_f32.bin")
	store_tensor(attn_y, "attn_y_f8.bin")
	store_tensor(attn_y, "attn_y_f8.safetensors")

#---------------------------------------------------------------------------------------------------

def run_block(run_full_attention: bool) -> None:
	run_ffn()
	run_attn(run_full_attention)

def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--create-inputs", action="store_true")
	parser.add_argument(
		"--skip-attn",
		action="store_true",
		help="skip the expensive full attention reference tensors",
	)
	args = parser.parse_args()

	if args.create_inputs:
		create_inputs()

	run_block(run_full_attention=not args.skip_attn)

if __name__ == "__main__":
	main()
