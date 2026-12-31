#!/usr/bin/env python3
"""Initialize the paired attention and FFN weights for a Full AttnRes stack."""

import argparse
import atexit
import base64
from functools import cache
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

from block_utils import (
	ATTN_OUT_I8_SCALE, ATTN_WIDTH, F8_DTYPE, FIXED_I8_SCALE, F_WIDTH, HEAD_DIM, K_I8_SCALE, KV_WIDTH,
	MODEL_DIM, N_HEADS, N_LEARNED_HEADS, N_POSITIONAL_HEADS, Q_WIDTH, ROOT, VOCAB_SIZE, e4m3_ftz,
)
from new_block import quantize_i8_codes, rms_norm


@cache
def model_rng() -> Path:
	build = TemporaryDirectory(prefix="x17ai-init-")
	atexit.register(build.cleanup)
	exe = Path(build.name) / "model_rng"
	subprocess.run(["rustc", "--edition=2024", "-O", ROOT / "src/model_rng.rs", "-o", exe], check=True)
	return exe


class NormalSamples:
	"""Separate streams for the layers, embedding, vocabulary and gates."""
	def __init__(self, seed: str | int, stream: int):
		self.legacy = isinstance(seed, int)
		if self.legacy:
			self.generator = torch.Generator(device="cpu").manual_seed(seed + stream)
		else:
			self.seed = base64.b64decode(seed, validate=True)
			if len(self.seed) != 48:
				raise ValueError("the base64 model seed must decode to 48 bytes")
			self.stream = stream

	def __call__(self, *shape: int) -> torch.Tensor:
		if self.legacy:
			return torch.randn(*shape, generator=self.generator, dtype=torch.float32)
		# Each tensor gets its own stream. Leave the initial block counter alone.
		nonce = int.from_bytes(self.seed[40:], "little") ^ self.stream
		seed = self.seed[:40] + nonce.to_bytes(8, "little")
		self.stream += 4
		count = math.prod(shape)
		raw = subprocess.check_output([model_rng(), str(count)], input=seed)
		if len(raw) != count * 4:
			raise ValueError("unexpected sample count from model_rng")
		return torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(shape)


def embedding_samples(seed: str | int, shape: tuple[int, int]) -> torch.Tensor:
	return NormalSamples(seed, 1)(*shape)


def split_master(values: torch.Tensor, *, legacy: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
	"""Split a single draw into the INT8 code and its signed 16-bit fraction."""
	unit = 1 << 16
	scaled = values.mul(FIXED_I8_SCALE).clamp_(-127, 127)
	if legacy:
		# Older PyTorch projections rounded the code first, with ties to even.
		codes = scaled.round()
		return codes.to(torch.int8), ((scaled - codes) * unit).round_().clamp_(-32768, 32767).short()
	# Match cuda/lion.cuh. At a half step the higher code owns remainder -32768.
	master = scaled.mul_(unit).round_().int()
	codes = (master + unit // 2) >> 16
	return codes.to(torch.int8), (master - codes * unit).short()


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


def init_embedding(directory: Path, seed: str | int) -> None:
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


def init_vocab(directory: Path, seed: str | int) -> None:
	directory.mkdir()
	values = NormalSamples(seed, 2)(VOCAB_SIZE, MODEL_DIM)
	codes, remainder = split_master(values)
	save_file({"weights": codes}, str(directory / "weights.safetensors"))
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


def init_gates(root: Path, pairs: int, seed: str | int, heads: int, dim: int) -> None:
	"""Add missing gate weights without changing Q or advancing the other parameter RNG."""
	rng = NormalSamples(seed, 3)
	for i in range(pairs):
		path = root / f"layer_{i}/attn/gate.safetensors"
		weights = rng(heads, dim)
		if not path.exists():
			codes, _ = split_master(weights, legacy=rng.legacy)
			save_file({"gate": codes}, str(path))


def pair_samples(sample: NormalSamples) -> dict[str, torch.Tensor]:
	# Keep the draw order stable so existing INT8 models can recover their remainders.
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


def init_branch_lion(
	pair: Path, branch: str, samples: dict[str, torch.Tensor], *, legacy: bool, create_weights: bool = False,
) -> None:
	"""Write both parts of new projections, or recover state for existing codes."""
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
			codes, remainder = split_master(samples[f"{branch}/{name}"], legacy=legacy)
			path = directory / f"{name}.safetensors"
			if create_weights:
				save_file({name: codes}, str(path))
			else:
				existing = load_file(str(path))[name]
				if existing.dtype != torch.int8 or existing.shape != codes.shape:
					raise ValueError(f"unexpected {branch} {name} codes")
				if not torch.equal(existing, codes):
					print(f"{branch} {name} differs from the seed. Starting from the decoded INT8 weights.")
					remainder.zero_()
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
	rng = NormalSamples(config["seed"], 0)
	gate_rng = NormalSamples(config["seed"], 3)
	# Consume the original draws even for pairs that already have state.
	for i in range(config["pairs"]):
		samples = pair_samples(rng)
		if branch == "attn":
			samples["attn/gate"] = gate_rng(N_HEADS, MODEL_DIM)
		init_branch_lion(output / f"layer_{i}", branch, samples, legacy=rng.legacy)


def init_pair(directory: Path, rng: NormalSamples, gate_rng: NormalSamples) -> None:
	def save(name: str, tensor: torch.Tensor) -> None:
		path = directory / f"{name}.safetensors"
		save_file({path.stem: tensor}, str(path))

	for branch in ("attn", "ffn"):
		(directory / branch).mkdir(parents=True)
	samples = pair_samples(rng)
	samples["attn/gate"] = gate_rng(N_HEADS, MODEL_DIM)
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
	for branch in ("ffn", "attn"):
		init_branch_lion(directory, branch, samples, legacy=rng.legacy, create_weights=True)


def init_model(output: Path, layers: int, seed: str | int) -> None:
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
	rng = NormalSamples(seed, 0)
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
		gate_rng = NormalSamples(seed, 3)
		for i in range(pairs):
			init_pair(root / f"layer_{i}", rng, gate_rng)
			print(f"Initialized pair {i + 1}/{pairs}", flush=True)
		(root / "config.json").write_text(json.dumps(config, indent=2) + "\n")
		root.rename(output)


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--output", type=Path, default=ROOT / "model")
	parser.add_argument("--layers", type=int, default=56, help="Attention and FFN each count as one layer (default: %(default)s)")
	parser.add_argument("--seed", help="48-byte base64 seed (default from model.init.json), or a legacy integer PyTorch seed")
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
		seed = args.seed
		if seed is None:
			seed = json.loads((ROOT / "model.init.json").read_text())["seed"]
		elif len(seed) != 64 and seed.lstrip("+-").isdecimal():
			seed = int(seed)
		init_model(args.output, args.layers, seed)
	except (ValueError, FileExistsError) as error:
		parser.error(str(error))
	print(f"Wrote {args.layers} layers in {args.layers // 2} pairs to {args.output}")
