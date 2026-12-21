#!/usr/bin/env python3
"""Verify exact INT8 copies independently of the learned heads' softmax errors."""

from pathlib import Path

import torch

from block_utils import HEAD_DIM, N_HEADS, N_INPUTS, N_LEARNED_HEADS, N_POSITIONAL_HEADS, Q_WIDTH, KV_WIDTH
from verify_i8_tensor import load_i8


def verify(root: Path, sinks: torch.Tensor, values: torch.Tensor) -> None:
	kv = load_i8(root / "kv_i8.safetensors", (N_INPUTS, KV_WIDTH))
	out = load_i8(root / "attn_out_i8.safetensors", (N_INPUTS, N_HEADS, HEAD_DIM))
	suffix = kv[:, 2*Q_WIDTH:].reshape(N_INPUTS, N_POSITIONAL_HEADS, HEAD_DIM)
	if not torch.equal(suffix, values[:, N_LEARNED_HEADS:]):
		raise ValueError(f"{root} positional KV suffix differs from the projected INT8 values")
	for lag in range(N_POSITIONAL_HEADS):
		head = N_LEARNED_HEADS + lag
		prefix = min(lag, N_INPUTS)
		if not torch.equal(out[:prefix, head], sinks[head].expand(prefix, -1)):
			raise ValueError(f"{root} head {head} did not use its sink for missing history")
		if not torch.equal(out[prefix:, head], values[:N_INPUTS-prefix, head]):
			raise ValueError(f"{root} head {head} did not copy V at lag {lag}")


if __name__ == "__main__":
	ref = Path("tmp/block_torch")
	sinks = load_i8(ref / "sinks_v_i8.safetensors")
	values = load_i8(ref / "v_i8.bin", (N_INPUTS, N_HEADS, HEAD_DIM))
	for root in (ref, Path("tmp/block_rust")):
		verify(root, sinks, values)
	print(f"OK: checked {N_POSITIONAL_HEADS} positional heads including sink fallback")
