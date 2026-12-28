#!/usr/bin/env python3
"""Check BF16 gate logits, per-head RMSNorm and gated positional routing."""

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
	logits = load_safetensor(root / "attn_gate_bf16.safetensors")
	assert logits.shape == (N_INPUTS, N_HEADS) and logits.dtype == torch.bfloat16
	torch.testing.assert_close(logits, load_safetensor("tmp/block_torch/attn_gate_bf16.safetensors"), atol=0, rtol=0)
	gates = logits.float().sigmoid()
	# Learned heads round only after gating. Positional V already rounded in KV.
	learned = out[:, :N_LEARNED_HEADS].float()
	rms = learned.square().mean(-1).sqrt()
	if (rms - gates[:, :N_LEARNED_HEADS] * ATTN_OUT_I8_SCALE).abs().max() > 0.501:
		raise ValueError(f"{root} learned head RMS differs from its gate")
	suffix = kv[:, 2*Q_WIDTH:].reshape(N_INPUTS, N_POSITIONAL_HEADS, HEAD_DIM)
	# CUDA and the FP64 reference can round opposite ways at a half-code.
	# Check the unrounded projection here, then gate the routed codes below.
	expected_v = values[:, N_LEARNED_HEADS:] * ATTN_OUT_I8_SCALE
	if not (suffix.float() - expected_v).abs().max() <= 0.50001:
		raise ValueError(f"{root} positional KV suffix exceeds INT8 rounding tolerance")
	# Learned heads still normalize the entire output, even for a sink-only row.
	learned = sinks[:N_LEARNED_HEADS].double()
	scale = (learned / FIXED_I8_SCALE).square().mean(-1, keepdim=True).add(L2_NORM_EPS).rsqrt()
	expected = learned * scale * (ATTN_OUT_I8_SCALE / FIXED_I8_SCALE)
	expected *= gates[0, :N_LEARNED_HEADS, None]
	if not torch.equal(out[0, :N_LEARNED_HEADS], expected.round().to(torch.int8)):
		raise ValueError(f"{root} first learned output differs from normalized sink V")
	for lag in range(N_POSITIONAL_HEADS):
		head = N_LEARNED_HEADS + lag
		prefix = min(lag, N_INPUTS)
		source = torch.cat((sinks[head].expand(prefix, -1), suffix[:N_INPUTS-prefix, lag]))
		expected = source.float() * gates[:, head, None]
		if (out[:, head].float() - expected).abs().max() > 0.50001:
			raise ValueError(f"{root} incorrect gated V or sink for head {head}, lag {lag}")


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
	print(f"OK: checked {N_HEADS} gated heads and {N_POSITIONAL_HEADS} positional lags including sinks")
