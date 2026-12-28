#!/usr/bin/env python3
"""Measure logit rounding and final INT8 rounding separately on the same head values."""

import math
from pathlib import Path

import torch

from block_utils import (
	ATTN_OUT_I8_SCALE, FIXED_I8_SCALE, HEAD_DIM, MODEL_DIM, N_HEADS, N_INPUTS, N_LEARNED_HEADS,
)
from verify_tensor import load_safetensor


def rms(x):
	return x.square().mean().sqrt().item()


def measure(name, values, scale):
	raw = (values * scale).round()
	clips = (raw.abs() > 127).sum().item()
	codes = raw.clamp(-127, 127)
	err = rms(codes / scale - values)
	signal = rms(values)
	zeros = (codes == 0).float().mean().item()
	print(f"{name}: RMS {signal:.6f}, rounding RMSE {err:.6f}, relative {err/signal:.3%}, "
		f"zeros {zeros:.3%}, clipped {clips}/{codes.numel()}")
	return err / signal


def main():
	ref = Path("tmp/block_torch")
	out = Path("tmp/block_rust")
	x = load_safetensor(ref / "x_i8.safetensors").float()
	weights = load_safetensor(ref / "attn_gate_weights_i8.safetensors").float()
	logits = (x @ weights.T) / (FIXED_I8_SCALE ** 2 * math.sqrt(MODEL_DIM))
	actual = load_safetensor(out / "attn_gate_bf16.safetensors")
	torch.testing.assert_close(actual, logits.bfloat16(), atol=0, rtol=0)
	gate = actual.float().sigmoid()
	print(f"Logit RMS {rms(logits):.6f}, sigmoid mean {gate.mean():.6f}, "
		f"RMS {rms(gate):.6f}, sigmoid RMSE from BF16 {rms(gate - logits.sigmoid()):.6f}")

	# Use the same pre-store reference for both cases to exclude differences in
	# upstream attention arithmetic. Positional V already rounded in the KV writer.
	shape = (N_INPUTS, N_HEADS, HEAD_DIM)
	norm = torch.from_file(str(ref / "attn_norm_f32.bin"), size=math.prod(shape), dtype=torch.float32).view(shape)
	gated = norm * gate.unsqueeze(-1)
	plain_err = measure("Ungated", norm, ATTN_OUT_I8_SCALE)
	gate_err = measure("Gated", gated, ATTN_OUT_I8_SCALE)
	print(f"Effective bits lost from INT8 rounding: {math.log2(gate_err / plain_err):.3f}")
	measure("Gated at twice the scale (simulation)", gated, 2 * ATTN_OUT_I8_SCALE)
	# Compare the learned heads separately because the positional path has a
	# second rounding step only when gated.
	learned = slice(None, N_LEARNED_HEADS)
	measure("Learned ungated", norm[:, learned], ATTN_OUT_I8_SCALE)
	measure("Learned gated", gated[:, learned], ATTN_OUT_I8_SCALE)
	codes = load_safetensor(out / "attn_out_i8.safetensors").view(shape)
	print(f"CUDA attention output zeros {(codes == 0).float().mean():.3%}, "
		f"peak code {codes.abs().max().item()}")


if __name__ == "__main__":
	main()
