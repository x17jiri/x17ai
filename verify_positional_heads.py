#!/usr/bin/env python3
"""Check per-head RMSNorm and exact positional routing after INT8 rounding."""

from pathlib import Path

import torch

from block_utils import (
	ATTN_OUT_I8_SCALE, ATTN_WIDTH, FIXED_I8_SCALE, HEAD_DIM, KV_WIDTH, L2_NORM_EPS,
	N_HEADS, N_INPUTS, N_LEARNED_HEADS, N_POSITIONAL_HEADS, Q_WIDTH,
)
from verify_i8_tensor import load_i8
from verify_tensor import load_safetensor


def verify(root: Path, sinks: torch.Tensor, reference_rrms: torch.Tensor, values: torch.Tensor) -> None:
	kv = load_i8(root / "kv_i8.safetensors", (N_INPUTS, KV_WIDTH))
	out = load_i8(root / "attn_out_i8.safetensors", (N_INPUTS, N_HEADS, HEAD_DIM))
	rrms = load_safetensor(root / "kv_rrms_f32.safetensors")
	assert rrms.shape == (N_INPUTS, N_HEADS)
	torch.testing.assert_close(rrms, reference_rrms, rtol=5e-7, atol=0)
	offsets = load_safetensor(root / "attn_m_f32.safetensors")
	assert offsets.shape == (N_LEARNED_HEADS, N_INPUTS) and offsets.isfinite().all()
	# Rounding each normalized component introduces at most half a code of RMS error.
	rms = out.float().square().mean(-1).sqrt()
	if (rms - ATTN_OUT_I8_SCALE).abs().max() > 0.501:
		raise ValueError(f"{root} attention output is not normalized per head")
	suffix = kv[:, 2*Q_WIDTH:].reshape(N_INPUTS, N_POSITIONAL_HEADS, HEAD_DIM)
	# CUDA and the FP64 reference can round opposite ways at a half-code.
	# Check the unrounded projection here, then require bit-exact copies below.
	expected_v = values[:, N_LEARNED_HEADS:] * ATTN_OUT_I8_SCALE
	if not (suffix.float() - expected_v).abs().max() <= 0.50001:
		raise ValueError(f"{root} positional KV suffix exceeds INT8 rounding tolerance")
	# Learned heads still normalize the entire output, even for a sink-only row.
	learned = sinks[:N_LEARNED_HEADS].double()
	scale = (learned / FIXED_I8_SCALE).square().mean(-1, keepdim=True).add(L2_NORM_EPS).rsqrt()
	expected = learned * scale * (ATTN_OUT_I8_SCALE / FIXED_I8_SCALE)
	if not torch.equal(out[0, :N_LEARNED_HEADS], expected.round().to(torch.int8)):
		raise ValueError(f"{root} first learned output differs from normalized sink V")
	for lag in range(N_POSITIONAL_HEADS):
		head = N_LEARNED_HEADS + lag
		prefix = min(lag, N_INPUTS)
		if not torch.equal(out[:prefix, head], sinks[head].expand(prefix, -1)):
			raise ValueError(f"{root} head {head} did not copy its fallback sink unchanged")
		if not torch.equal(out[prefix:, head], suffix[:N_INPUTS-prefix, lag]):
			raise ValueError(f"{root} head {head} did not copy V at lag {lag}")


if __name__ == "__main__":
	ref = Path("tmp/block_torch")
	sinks = load_i8(ref / "sinks_v_i8.safetensors")
	scales = torch.full((N_HEADS,), FIXED_I8_SCALE)
	scales[N_LEARNED_HEADS:] = ATTN_OUT_I8_SCALE
	if (sinks.float().square().mean(-1).sqrt() - scales).abs().max() > 0.501:
		raise ValueError("Regenerate the sink fixtures with python new_block.py --create-inputs")
	values = torch.from_file(str(ref / "v_f32.bin"), dtype=torch.float32, size=N_INPUTS*ATTN_WIDTH)
	values = values.reshape(N_INPUTS, N_HEADS, HEAD_DIM)
	codes = load_i8(ref / "v_i8.bin", (N_INPUTS, N_HEADS, HEAD_DIM))
	if not (codes.float() - values*scales.float()[None, :, None]).abs().max() <= 0.50001:
		raise ValueError("V fixture scale mismatch")
	rrms = load_safetensor(ref / "kv_rrms_f32.safetensors")
	for root in (ref, Path("tmp/block_rust")):
		verify(root, sinks, rrms, values)
	print(f"OK: checked {N_HEADS} normalized heads and {N_POSITIONAL_HEADS} positional lags including sinks")
