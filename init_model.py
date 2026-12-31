#!/usr/bin/env python3
"""Initialize the paired attention and FFN weights for a Full AttnRes stack."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

from block_utils import (
	ATTN_OUT_I8_SCALE, ATTN_WIDTH, F8_DTYPE, FIXED_I8_SCALE, F_WIDTH, HEAD_DIM, K_I8_SCALE, KV_WIDTH,
	MODEL_DIM, N_HEADS, N_LEARNED_HEADS, N_POSITIONAL_HEADS, Q_WIDTH, ROOT, VOCAB_SIZE, e4m3_ftz,
)
from new_block import quantize_i8_codes, rms_norm


def embedding_samples(seed: int, shape: tuple[int, int]) -> torch.Tensor:
	# Separate RNG so adding the input table leaves the layer weights unchanged.
	rng = torch.Generator(device="cpu").manual_seed(seed + 1)
	return torch.randn(*shape, generator=rng, dtype=torch.float32)


def init_embedding_lion(directory: Path, master: torch.Tensor) -> None:
	state = directory / "embedding/lion"
	state.parent.mkdir(exist_ok=True)
	with TemporaryDirectory(dir=state.parent) as tmp:
		momentum = torch.zeros_like(master, dtype=torch.bfloat16)
		save_file({"master": master}, str(Path(tmp) / "master.safetensors"))
		save_file({"momentum": momentum}, str(Path(tmp) / "momentum.safetensors"))
		Path(tmp).rename(state)


def add_embedding_lion(directory: Path) -> None:
	"""Recover the original FP32 values only if they reproduce the existing lookup table."""
	config = json.loads((directory / "config.json").read_text())
	shape = (config["VOCAB_SIZE"], config["MODEL_DIM"])
	codes = load_file(str(directory / "embedding.safetensors")).get("embedding")
	if codes is None or codes.shape != shape or codes.dtype != F8_DTYPE:
		raise ValueError("expected an E4M3 embedding table matching config.json")
	state = directory / "embedding/lion"
	if state.exists():
		for name, dtype in (("master", torch.float32), ("momentum", torch.bfloat16)):
			path = state / f"{name}.safetensors"
			tensor = load_file(str(path)).get(name) if path.is_file() else None
			if tensor is None or tensor.shape != shape or tensor.dtype != dtype:
				raise ValueError(f"missing or invalid embedding state in {path}")
		return
	master = embedding_samples(config["seed"], shape)
	if not torch.equal(e4m3_ftz(master).to(F8_DTYPE).view(torch.uint8), codes.view(torch.uint8)):
		print("Embedding differs from the seed. Starting from the decoded E4M3 weights.")
		master = codes.float()
	init_embedding_lion(directory, master)


def init_embedding(directory: Path, seed: int) -> None:
	weights = embedding_samples(seed, (VOCAB_SIZE, MODEL_DIM))
	save_file({"embedding": e4m3_ftz(weights).to(F8_DTYPE)}, str(directory / "embedding.safetensors"))
	init_embedding_lion(directory, weights)


def convert_embedding(directory: Path) -> None:
	"""Preserve the history codes produced by the old INT8 lookup kernel."""
	config = json.loads((directory / "config.json").read_text())
	path = directory / "embedding.safetensors"
	table = load_file(str(path))
	if table.keys() != {"embedding"} or table["embedding"].shape != (config["VOCAB_SIZE"], config["MODEL_DIM"]):
		raise ValueError("expected one embedding table matching config.json")
	weights = table["embedding"]
	if weights.dtype == F8_DTYPE:
		return
	if weights.dtype != torch.int8 or config["FIXED_I8_SCALE"] != FIXED_I8_SCALE:
		raise ValueError("expected INT8 ×8 embedding weights")
	values = weights.float() / FIXED_I8_SCALE
	# The old CUDA encoder rounded exact midpoints away from zero. Move one
	# FP32 step outward to reproduce that rule with PyTorch's ties-to-even cast.
	codes = torch.nextafter(values, 2 * values).to(F8_DTYPE)
	with TemporaryDirectory(dir=directory) as tmp:
		converted = Path(tmp) / path.name
		save_file({"embedding": codes}, str(converted))
		converted.replace(path)


def init_vocab(directory: Path, seed: int) -> None:
	directory.mkdir()
	rng = torch.Generator(device="cpu").manual_seed(seed + 2)
	# Round the master once, then split at the same half-step as Lion.
	unit = 1 << 16
	values = torch.randn(VOCAB_SIZE, MODEL_DIM, generator=rng, dtype=torch.float32)
	master = values.mul_(FIXED_I8_SCALE).clamp_(-127, 127).mul_(unit).round_().int()
	codes = (master + unit // 2) >> 16
	remainder = (master - codes * unit).short()
	save_file({"weights": codes.to(torch.int8)}, str(directory / "weights.safetensors"))
	save_file({"remainder": remainder}, str(directory / "remainder.safetensors"))
	momentum = torch.zeros_like(codes, dtype=torch.bfloat16)
	save_file({"momentum": momentum}, str(directory / "momentum.safetensors"))


def load_queries(path: Path, receivers: int, dim: int) -> tuple[torch.Tensor, bool]:
	"""Return the active queries and whether the file had an unused first row."""
	table = load_file(str(path))
	if table.keys() != {"attnres_q"}:
		raise ValueError("expected one attnres_q tensor")
	q = table["attnres_q"]
	if q.dtype != torch.float32 or q.ndim != 2 or q.shape[1] != dim:
		raise ValueError(f"expected FP32 AttnRes queries of width {dim}")
	if len(q) == receivers:
		return q[1:], True
	if len(q) != receivers - 1:
		raise ValueError(f"unexpected AttnRes query count for {receivers} receivers")
	return q, False


def init_query_lion(output: Path, queries: torch.Tensor) -> None:
	"""FP32 queries are their own master weights. Preserve existing momentum."""
	state = output / "attnres/lion"
	state.mkdir(exist_ok=True)
	path = state / "q_momentum.safetensors"
	if path.exists():
		momentum = load_file(str(path)).get("q_momentum")
		if momentum is None or momentum.shape != queries.shape or momentum.dtype != torch.bfloat16:
			raise ValueError(f"invalid AttnRes momentum in {path}")
		return
	with TemporaryDirectory(dir=state) as tmp:
		new = Path(tmp) / path.name
		save_file({"q_momentum": torch.zeros_like(queries, dtype=torch.bfloat16)}, str(new))
		path.hardlink_to(new)


def compact_queries(output: Path) -> None:
	config = json.loads((output / "config.json").read_text())
	path = output / "attnres/attnres_q.safetensors"
	receivers = config["layers"] + int((output / "vocab").is_dir())
	queries, legacy = load_queries(path, receivers, config["MODEL_DIM"])
	if not legacy:
		return
	with TemporaryDirectory(dir=path.parent) as tmp:
		converted = Path(tmp) / path.name
		save_file({"attnres_q": queries}, str(converted))
		converted.replace(path)


def add_vocab(output: Path) -> None:
	"""Extend a stack initialized before the vocabulary projection was added."""
	config = json.loads((output / "config.json").read_text())
	if config["MODEL_DIM"] != MODEL_DIM or config["VOCAB_SIZE"] != VOCAB_SIZE or config["FIXED_I8_SCALE"] != FIXED_I8_SCALE:
		raise ValueError("model dimensions or weight scale differ from the current configuration")
	if (output / "vocab").exists():
		raise FileExistsError(f"{output}/vocab already exists")
	path = output / "attnres/attnres_q.safetensors"
	queries, _ = load_queries(path, config["layers"], MODEL_DIM)
	with TemporaryDirectory(dir=output) as tmp:
		root = Path(tmp)
		init_vocab(root / "vocab", config["seed"])
		queries = torch.cat((queries, queries.new_zeros(1, MODEL_DIM)))
		save_file({"attnres_q": queries}, str(root / path.name))
		(root / path.name).replace(path)
		(root / "vocab").rename(output / "vocab")
	init_query_lion(output, queries)


def init_gates(root: Path, pairs: int, seed: int, heads: int, dim: int) -> None:
	"""Add missing gate weights without changing Q or advancing the other parameter RNG."""
	rng = torch.Generator(device="cpu").manual_seed(seed + 3)
	for i in range(pairs):
		path = root / f"layer_{i}/attn/gate.safetensors"
		weights = torch.randn(heads, dim, generator=rng, dtype=torch.float32)
		if not path.exists():
			save_file({"gate": quantize_i8_codes(weights).to(torch.int8)}, str(path))


def pair_samples(rng: torch.Generator) -> dict[str, torch.Tensor]:
	# Keep the draw order stable so existing INT8 models can recover their remainders.
	def sample(rows: int, cols: int) -> torch.Tensor:
		return torch.randn(rows, cols, generator=rng, dtype=torch.float32)

	return {
		"attn/q": sample(Q_WIDTH, MODEL_DIM),
		"attn/kv": sample(KV_WIDTH, MODEL_DIM),
		"attn/y": sample(MODEL_DIM, ATTN_WIDTH),
		"attn/sinks_k": sample(N_LEARNED_HEADS, HEAD_DIM),
		"attn/sinks_v": sample(N_HEADS, HEAD_DIM),
		"ffn/f": sample(2 * F_WIDTH, MODEL_DIM),
		"ffn/y": sample(MODEL_DIM, F_WIDTH),
	}


def sink_master(directory: Path, samples: dict[str, torch.Tensor]) -> torch.Tensor:
	"""Reconstruct the original unnormalized vectors if they still match the INT8 sinks."""
	masters = []
	for name in ("sinks_k", "sinks_v"):
		values = samples[f"attn/{name}"]
		codes = load_file(str(directory / f"{name}.safetensors"))[name]
		if codes.dtype != torch.int8 or codes.shape != values.shape:
			raise ValueError(f"unexpected {name} codes")
		scale = values.new_full((len(values), 1), K_I8_SCALE if name == "sinks_k" else FIXED_I8_SCALE)
		scale[N_LEARNED_HEADS:] = ATTN_OUT_I8_SCALE
		normalized, _ = rms_norm(values)
		matches = (quantize_i8_codes(normalized, scale) == codes).all(dim=1, keepdim=True)
		masters.append(torch.where(matches, values, codes.float() / scale))
	return torch.cat(masters)


def init_branch_lion(pair: Path, branch: str, samples: dict[str, torch.Tensor]) -> None:
	"""Add state without changing the existing projection weight codes."""
	directory = pair / branch
	names = {"ffn": ("f", "y"), "attn": ("q", "gate", "kv", "y", "sinks")}[branch]
	state = directory / "lion"
	with TemporaryDirectory(dir=directory) as tmp:
		if branch == "attn":
			# The FP32 temperatures are their own masters, including the unused positional slots.
			path = state / "temperature_momentum.safetensors"
			if path.exists():
				momentum = load_file(str(path)).get("temperature_momentum")
				if momentum is None or momentum.shape != (N_HEADS, 1) or momentum.dtype != torch.bfloat16:
					raise ValueError(f"invalid temperature momentum in {path}")
			else:
				momentum = torch.zeros(N_HEADS, 1, dtype=torch.bfloat16)
				save_file({"temperature_momentum": momentum}, str(Path(tmp) / path.name))
		for name in names:
			kind = "master" if name == "sinks" else "remainder"
			present = [(state / f"{name}_{suffix}.safetensors").exists() for suffix in (kind, "momentum")]
			if all(present):
				continue
			if any(present):
				raise ValueError(f"incomplete Lion state for {state}/{name}")
			if name == "sinks":
				master = sink_master(directory, samples)
				momentum = torch.zeros_like(master, dtype=torch.bfloat16)
				save_file({"sinks_master": master}, str(Path(tmp) / "sinks_master.safetensors"))
				save_file({"sinks_momentum": momentum}, str(Path(tmp) / "sinks_momentum.safetensors"))
				continue
			values = samples[f"{branch}/{name}"]
			codes = load_file(str(directory / f"{name}.safetensors"))[name]
			if codes.dtype != torch.int8 or codes.shape != values.shape:
				raise ValueError(f"unexpected {branch} {name} codes")
			if torch.equal(codes, quantize_i8_codes(values).to(torch.int8)):
				# Preserve the original nearest-even codes, including half-step ties.
				diff = values.mul(FIXED_I8_SCALE).clamp_(-127, 127).sub_(codes)
				remainder = diff.mul_(65536).round_().clamp_(-32768, 32767).short()
			else:
				print(f"{branch} {name} differs from the seed. Starting from the decoded INT8 weights.")
				remainder = torch.zeros_like(codes, dtype=torch.int16)
			momentum = torch.zeros_like(codes, dtype=torch.bfloat16)
			for kind, tensor in (("remainder", remainder), ("momentum", momentum)):
				key = f"{name}_{kind}"
				save_file({key: tensor}, str(Path(tmp) / f"{key}.safetensors"))
		if state.exists():
			for path in Path(tmp).iterdir():
				(state / path.name).hardlink_to(path)
		else:
			Path(tmp).rename(state)


def add_projection_lion(output: Path, branch: str) -> None:
	config = json.loads((output / "config.json").read_text())
	if config["FIXED_I8_SCALE"] != FIXED_I8_SCALE or config["pairs"] < 1:
		raise ValueError("incompatible projection configuration")
	rng = torch.Generator(device="cpu").manual_seed(config["seed"])
	gate_rng = torch.Generator(device="cpu").manual_seed(config["seed"] + 3)
	# Consume the original draws even for pairs that already have state.
	for i in range(config["pairs"]):
		samples = pair_samples(rng)
		if branch == "attn":
			samples["attn/gate"] = torch.randn(N_HEADS, MODEL_DIM, generator=gate_rng, dtype=torch.float32)
		init_branch_lion(output / f"layer_{i}", branch, samples)


def init_pair(directory: Path, rng: torch.Generator, gate_rng: torch.Generator) -> None:
	def save(name: str, tensor: torch.Tensor) -> None:
		path = directory / f"{name}.safetensors"
		save_file({path.stem: tensor}, str(path))

	for branch in ("attn", "ffn"):
		(directory / branch).mkdir(parents=True)
	samples = pair_samples(rng)
	samples["attn/gate"] = torch.randn(N_HEADS, MODEL_DIM, generator=gate_rng, dtype=torch.float32)
	# KV uses learned K/V pairs followed by fixed V. GeGLU interleaves gate and linear rows.
	for name in ("attn/q", "attn/gate", "attn/kv", "attn/y", "ffn/f", "ffn/y"):
		save(name, quantize_i8_codes(samples[name]).to(torch.int8))
	keys, _ = rms_norm(samples["attn/sinks_k"])
	save("attn/sinks_k", quantize_i8_codes(keys, K_I8_SCALE).to(torch.int8))
	values, _ = rms_norm(samples["attn/sinks_v"])
	# Learned sinks enter the weighted sum. Positional sinks are gated at the receiving token.
	sink_v = quantize_i8_codes(values)
	sink_v[N_LEARNED_HEADS:] = quantize_i8_codes(values[N_LEARNED_HEADS:], ATTN_OUT_I8_SCALE)
	save("attn/sinks_v", sink_v.to(torch.int8))
	temperature = torch.zeros(N_HEADS, 1, dtype=torch.float32)
	temperature[:N_LEARNED_HEADS] = 1.0
	save("attn/temperature", temperature)
	init_branch_lion(directory, "ffn", samples)
	init_branch_lion(directory, "attn", samples)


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
		"ATTENTION_WINDOWS": [128, 256, 512, 1024, 2048, 4096, 8192, 0],
		"FIXED_I8_SCALE": FIXED_I8_SCALE, "K_I8_SCALE": K_I8_SCALE,
		"ATTN_OUT_I8_SCALE": ATTN_OUT_I8_SCALE,
	}
	rng = torch.Generator(device="cpu").manual_seed(seed)
	output.parent.mkdir(parents=True, exist_ok=True)
	# Publish only a complete model. Each tensor can be freed after writing.
	with TemporaryDirectory(dir=output.parent) as tmp:
		root = Path(tmp)
		init_embedding(root, seed)
		init_vocab(root / "vocab", seed)
		# First attention needs no query. FFN i uses row 2*i, then attention
		# i+1 uses row 2*i+1. The final row feeds the vocabulary head.
		(root / "attnres").mkdir()
		queries = torch.zeros(layers, MODEL_DIM, dtype=torch.float32)
		save_file({"attnres_q": queries}, str(root / "attnres/attnres_q.safetensors"))
		init_query_lion(root, queries)
		gate_rng = torch.Generator(device="cpu").manual_seed(seed + 3)
		for i in range(pairs):
			init_pair(root / f"layer_{i}", rng, gate_rng)
		(root / "config.json").write_text(json.dumps(config, indent=2) + "\n")
		root.rename(output)


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--output", type=Path, default=ROOT / "model")
	parser.add_argument("--layers", type=int, default=56, help="Attention and FFN each count as one layer (default: %(default)s)")
	parser.add_argument("--seed", type=int, default=42)
	extend = parser.add_mutually_exclusive_group()
	extend.add_argument("--compact-queries", action="store_true", help="Remove the unused first AttnRes query from an existing stack")
	extend.add_argument("--convert-embedding", action="store_true", help="Convert an existing INT8 embedding table to E4M3 in place")
	extend.add_argument("--add-gates", action="store_true", help="Initialize missing attention gate weights in an existing stack")
	extend.add_argument("--add-attn-lion", action="store_true", help="Add missing Lion state for attention projections, sinks and temperatures")
	extend.add_argument("--add-attnres-lion", action="store_true", help="Add missing Lion momentum for AttnRes queries")
	extend.add_argument("--add-embedding-lion", action="store_true", help="Add the FP32 embedding master and BF16 Lion momentum")
	extend.add_argument("--add-ffn-lion", action="store_true", help="Add missing Lion state for all FFN projections")
	extend.add_argument("--add-vocab", action="store_true", help="Extend an existing stack with an output head and final query")
	args = parser.parse_args()
	try:
		if args.compact_queries:
			compact_queries(args.output)
			print(f"AttnRes query table in {args.output} uses the compact layout")
			raise SystemExit(0)
		if args.convert_embedding:
			convert_embedding(args.output)
			print(f"Embedding table in {args.output} is E4M3")
			raise SystemExit(0)
		if args.add_embedding_lion:
			add_embedding_lion(args.output)
			print(f"Embedding Lion state ready in {args.output}")
			raise SystemExit(0)
		if args.add_gates:
			config = json.loads((args.output / "config.json").read_text())
			init_gates(args.output, config["pairs"], config["seed"], config["N_HEADS"], config["MODEL_DIM"])
			print(f"Initialized missing attention gates in {args.output}")
			raise SystemExit(0)
		if args.add_attnres_lion:
			config = json.loads((args.output / "config.json").read_text())
			if not (args.output / "vocab").is_dir():
				raise ValueError("add the vocabulary head first with --add-vocab")
			queries, legacy = load_queries(args.output / "attnres/attnres_q.safetensors", config["layers"] + 1, config["MODEL_DIM"])
			if legacy:
				raise ValueError("compact the query table first with --compact-queries")
			init_query_lion(args.output, queries)
			print(f"AttnRes query momentum ready in {args.output}")
			raise SystemExit(0)
		if args.add_ffn_lion or args.add_attn_lion:
			branch = "ffn" if args.add_ffn_lion else "attn"
			add_projection_lion(args.output, branch)
			print(f"Lion state ready for all {branch} layers in {args.output}")
			raise SystemExit(0)
		if args.add_vocab:
			add_vocab(args.output)
			print(f"Added vocabulary head and final query to {args.output}")
			raise SystemExit(0)
		init_model(args.output, args.layers, args.seed)
	except (ValueError, FileExistsError) as error:
		parser.error(str(error))
	print(f"Wrote {args.layers} layers in {args.layers // 2} pairs to {args.output}")
