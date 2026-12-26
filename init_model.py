#!/usr/bin/env python3
"""Initialize the paired attention and FFN weights for a Full AttnRes stack."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from block_utils import (
	ATTN_WIDTH, FIXED_I8_SCALE, F_WIDTH, HEAD_DIM, K_I8_SCALE, KV_WIDTH,
	MODEL_DIM, N_HEADS, N_LEARNED_HEADS, N_POSITIONAL_HEADS, Q_WIDTH, ROOT,
)
from new_block import quantize_i8_codes, rms_norm

VOCAB_SIZE = 32768


def init_embedding(directory: Path, seed: int) -> None:
	# Separate RNG so adding the input table leaves the layer weights unchanged.
	rng = torch.Generator(device="cpu").manual_seed(seed + 1)
	weights = torch.randn(VOCAB_SIZE, MODEL_DIM, generator=rng, dtype=torch.float32)
	codes = quantize_i8_codes(weights).to(torch.int8)
	save_file({"embedding": codes}, str(directory / "embedding.safetensors"))


def init_pair(directory: Path, rng: torch.Generator) -> None:
	def save(name: str, tensor: torch.Tensor) -> None:
		path = directory / f"{name}.safetensors"
		save_file({path.stem: tensor}, str(path))

	def weights(rows: int, cols: int) -> torch.Tensor:
		# Projection scaling is applied in the GEMM epilogue.
		values = torch.randn(rows, cols, generator=rng, dtype=torch.float32)
		return quantize_i8_codes(values).to(torch.int8)

	for branch in ("attn", "ffn"):
		(directory / branch).mkdir(parents=True)

	save("attn/q", weights(Q_WIDTH, MODEL_DIM))
	# Rows are independent. Draw in packed order: learned K/V pairs, then fixed V.
	save("attn/kv", weights(KV_WIDTH, MODEL_DIM))
	save("attn/y", weights(MODEL_DIM, ATTN_WIDTH))
	keys = torch.randn(N_LEARNED_HEADS, HEAD_DIM, generator=rng, dtype=torch.float32)
	keys, _ = rms_norm(keys)
	save("attn/sinks_k", quantize_i8_codes(keys, K_I8_SCALE).to(torch.int8))
	save("attn/sinks_v", weights(N_HEADS, HEAD_DIM))
	temperature = torch.zeros(N_HEADS, 1, dtype=torch.float32)
	temperature[:N_LEARNED_HEADS] = 1.0
	save("attn/temperature", temperature)

	# The GeGLU projection has interleaved gate and linear rows.
	save("ffn/f", weights(2 * F_WIDTH, MODEL_DIM))
	save("ffn/y", weights(MODEL_DIM, F_WIDTH))


def init_model(output: Path, layers: int, seed: int) -> None:
	if layers <= 0 or layers % 2:
		raise ValueError("layers must be a positive even count of attention and FFN layers")
	if output.exists():
		raise FileExistsError(f"{output} already exists. Choose a new directory with --output")
	pairs = layers // 2
	config = {
		"seed": seed, "layers": layers, "pairs": pairs,
		"VOCAB_SIZE": VOCAB_SIZE,
		"MODEL_DIM": MODEL_DIM, "F_WIDTH": F_WIDTH, "HEAD_DIM": HEAD_DIM,
		"N_HEADS": N_HEADS, "N_POSITIONAL_HEADS": N_POSITIONAL_HEADS,
		"FIXED_I8_SCALE": FIXED_I8_SCALE, "K_I8_SCALE": K_I8_SCALE,
	}
	rng = torch.Generator(device="cpu").manual_seed(seed)
	output.parent.mkdir(parents=True, exist_ok=True)
	# Publish only a complete model. Each tensor can be freed after writing.
	with TemporaryDirectory(dir=output.parent) as tmp:
		root = Path(tmp)
		init_embedding(root, seed)
		# Each pair uses row 2*i for attention and row 2*i+1 for FFN.
		(root / "attnres").mkdir()
		queries = torch.zeros(layers, MODEL_DIM, dtype=torch.float32)
		save_file({"attnres_q": queries}, str(root / "attnres/attnres_q.safetensors"))
		for i in range(pairs):
			init_pair(root / f"layer_{i}", rng)
		(root / "config.json").write_text(json.dumps(config, indent=2) + "\n")
		root.rename(output)


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--output", type=Path, default=ROOT / "model")
	parser.add_argument("--layers", type=int, default=64, help="Attention and FFN each count as one layer")
	parser.add_argument("--seed", type=int, default=42)
	args = parser.parse_args()
	try:
		init_model(args.output, args.layers, args.seed)
	except (ValueError, FileExistsError) as error:
		parser.error(str(error))
	print(f"Wrote {args.layers} layers in {args.layers // 2} pairs to {args.output}")
