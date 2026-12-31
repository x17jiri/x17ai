#!/usr/bin/env python3
"""Train a 16K byte-level BPE on the prepared FineWeb-Edu training split."""

import argparse
import csv
import hashlib
import json
from fractions import Fraction
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from jsonc import load_jsonc

ROOT = Path(__file__).resolve().parent
VOCAB_SIZE = load_jsonc(ROOT / "block.config.json")["VOCAB_SIZE"]
EOT = 0
FIRST_MERGE = 1 + 256  # EOT and every possible byte


def sha256(path):
	with path.open("rb") as f:
		return hashlib.file_digest(f, "sha256").hexdigest()


def documents(source, manifest, split):
	"""Recover whole documents, omitting the ID that separates them on disk."""
	tokenizer = PrunedBPE.load(source / "tokenizer.json")
	meta = manifest[split]
	stream = np.memmap(source / meta["file"], dtype=manifest["dtype"], mode="r")
	ends = np.flatnonzero(stream == manifest["eot_id"])
	if len(ends) != meta["documents"] or len(stream) != meta["tokens"] or ends[-1] + 1 != len(stream):
		raise ValueError(f"Incorrect document boundaries in {split}")
	start = 0
	for i in range(0, len(ends), 256):
		batch = []
		for end in ends[i:i+256]:
			batch.append(stream[start:end].tolist())
			start = end + 1
		yield tokenizer.decode_batch(batch)


def train_bpe(batches, size):
	tokenizer = Tokenizer(models.BPE())
	tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
		pre_tokenizers.Split(Regex(r"[()\[\]{}]"), behavior="isolated"),
		pre_tokenizers.Digits(individual_digits=True),
		pre_tokenizers.ByteLevel(add_prefix_space=False),
	])
	tokenizer.decoder = decoders.ByteLevel()
	trainer = trainers.BpeTrainer(
		vocab_size=size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
		special_tokens=["<|endoftext|>"], show_progress=False,
	)
	tokenizer.train_from_iterator(batches, trainer=trainer)
	return tokenizer


def count_tokens(tokenizer, batches):
	counts = np.zeros(tokenizer.get_vocab_size(), dtype=np.int64)
	for texts in batches:
		encoded = tokenizer.encode_batch_fast(texts, add_special_tokens=False)
		ids = list(chain.from_iterable(row.ids for row in encoded))
		counts += np.bincount(ids, minlength=len(counts))
	return counts


def merge_pairs(model):
	# A merge refers to internal BPE IDs, including pieces with no embedding.
	pairs = [None] * FIRST_MERGE
	vocab = model["vocab"]
	for merge in model["merges"]:
		left, right = merge.split(" ") if isinstance(merge, str) else merge
		if vocab[left + right] != len(pairs) or max(vocab[left], vocab[right]) >= len(pairs):
			raise ValueError("Expected a byte-level vocabulary in merge order")
		pairs.append((vocab[left], vocab[right]))
	return pairs


def construction_counts(pairs, counts):
	# Undo the merges to count every construction of a piece, including those
	# inside longer tokens. A pair of identical children uses the piece twice.
	created = list(map(int, counts))
	for i in reversed(range(FIRST_MERGE, len(pairs))):
		for child in pairs[i]:
			created[child] += created[i]
	return created


def select_merges(pairs, counts, size, absorb_percent):
	"""Find the first merge prefix with exactly size model-visible tokens."""
	threshold = Fraction(str(absorb_percent)) / 100
	if not 0 < threshold <= 1:
		raise ValueError("absorb_percent must be in (0, 100]")
	if len(pairs) != len(counts) or size <= FIRST_MERGE:
		raise ValueError("Expected a count for every piece and room for learned tokens")
	created = construction_counts(pairs, counts)

	# Replay by rank. Once a piece crosses the threshold it stays hidden,
	# since later merges can only consume more of it. Keep all byte IDs.
	used = [0] * len(pairs)
	hidden = set()
	for i in range(FIRST_MERGE, len(pairs)):
		for child in pairs[i]:
			used[child] += created[i]
			if (child >= FIRST_MERGE and
					used[child] * threshold.denominator >= created[child] * threshold.numerator):
				hidden.add(child)
		limit = i + 1
		if limit - len(hidden) == size:
			return limit, hidden, created[:limit], used[:limit]
	raise ValueError(f"Too few visible tokens for {size} entries. Train more merges or raise the threshold.")


class PrunedBPE:
	"""Run ordinary BPE, then expand any remaining internal-only pieces."""

	def __init__(self, bpe, hidden):
		self.bpe = bpe
		self.hidden = set(hidden)
		self.pairs = merge_pairs(json.loads(bpe.to_str())["model"])
		if any(i < FIRST_MERGE or i >= len(self.pairs) for i in self.hidden):
			raise ValueError("Only learned BPE merges can be hidden")
		self.visible = []
		self.expansion = []
		for i, pair in enumerate(self.pairs):
			if i in self.hidden:
				left, right = pair
				self.expansion.append(self.expansion[left] + self.expansion[right])
			else:
				self.expansion.append([len(self.visible)])
				self.visible.append(i)

	def encode_batch(self, texts, bpe_counts=None):
		rows = [r.ids for r in self.bpe.encode_batch_fast(texts, add_special_tokens=False)]
		if bpe_counts is not None:
			bpe_counts += np.bincount(list(chain.from_iterable(rows)), minlength=len(bpe_counts))
		return [[x for i in row for x in self.expansion[i]] for row in rows]

	def encode(self, text):
		return self.encode_batch([text])[0]

	def decode(self, ids):
		return self.bpe.decode([self.visible[i] for i in ids], skip_special_tokens=False)

	def decode_batch(self, rows):
		ids = [[self.visible[i] for i in row] for row in rows]
		return self.bpe.decode_batch(ids, skip_special_tokens=False)

	def save(self, path):
		config = {"bpe": json.loads(self.bpe.to_str()), "hidden_ids": sorted(self.hidden)}
		Path(path).write_text(json.dumps(config, ensure_ascii=False) + "\n")

	@classmethod
	def load(cls, path):
		config = json.loads(Path(path).read_text())
		return cls(Tokenizer.from_str(json.dumps(config["bpe"])), config["hidden_ids"])


def prune(tokenizer, counts, size, absorb_percent):
	config = json.loads(tokenizer.to_str())
	model = config["model"]
	limit, hidden, created, used = select_merges(merge_pairs(model), counts, size, absorb_percent)
	model["vocab"] = {s: i for s, i in model["vocab"].items() if i < limit}
	model["merges"] = model["merges"][:limit - FIRST_MERGE]
	bpe = Tokenizer.from_str(json.dumps(config))
	return PrunedBPE(bpe, hidden), created, used


def write_split(root, split, tokenizer, batches, bpe_counts=None):
	path = root / split / "0000.bin"
	path.parent.mkdir()
	counts = np.zeros(len(tokenizer.visible), dtype=np.int64)
	with path.open("xb") as f:
		for texts in batches:
			rows = tokenizer.encode_batch(texts, bpe_counts)
			if any(EOT in row for row in rows) or tokenizer.decode_batch(rows) != texts:
				raise ValueError(f"Document failed round-trip in {split}")
			for row in rows:
				row.append(EOT)
			ids = np.fromiter(chain.from_iterable(rows), dtype="<u2")
			counts += np.bincount(ids, minlength=len(counts))
			f.write(ids.tobytes())
	print(f"{split}: {counts[EOT]:,} documents, {counts.sum():,} tokens", flush=True)
	return counts, {
		"file": str(path.relative_to(root)), "tokens": int(counts.sum()),
		"documents": int(counts[EOT]), "sha256": sha256(path),
	}


def write_vocabulary(path, tokenizer, created, used, train, validation):
	# A blank model ID marks a piece used only inside the tokenizer.
	model_ids = {bpe: model for model, bpe in enumerate(tokenizer.visible)}
	with path.open("w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow([
			"model_id", "text_repr", "bytelevel_piece_repr", "bpe_id", "left_bpe_id", "right_bpe_id",
			"created", "absorbed", "absorbed_percent", "train_count", "validation_count",
		])
		for i, pair in enumerate(tokenizer.pairs):
			model = model_ids.get(i)
			writer.writerow([
				model, repr(tokenizer.bpe.decode([i], skip_special_tokens=False)),
				repr(tokenizer.bpe.id_to_token(i)), i, *(pair or (None, None)),
				created[i], used[i], f"{100 * used[i] / created[i]:.6f}" if created[i] else None,
				train[model] if model is not None else 0, validation[model] if model is not None else 0,
			])


def build(source, output, absorb_percent):
	if output.exists():
		raise FileExistsError(f"Choose a fresh output directory instead of {output}")
	meta = json.loads((source / "manifest.json").read_text())
	print("Learning BPE merges from the training split", flush=True)
	# Learn extra candidates to replace the internal-only pieces.
	bpe = train_bpe(documents(source, meta, "train"), 2 * VOCAB_SIZE)
	print("Counting training tokens", flush=True)
	counts = count_tokens(bpe, documents(source, meta, "train"))
	tokenizer, _, _ = prune(bpe, counts, VOCAB_SIZE, absorb_percent)
	write_corpus(output, meta, tokenizer, absorb_percent,
		documents(source, meta, "train"), documents(source, meta, "validation"))


def write_corpus(output, meta, tokenizer, absorb_percent, training, validation):
	print(f"{len(tokenizer.visible):,} model IDs, {len(tokenizer.hidden)} internal-only pieces", flush=True)

	output.parent.mkdir(parents=True, exist_ok=True)
	with TemporaryDirectory(dir=output.parent) as tmp:
		root = Path(tmp)
		path = root / "tokenizer.json"
		tokenizer.save(path)
		tokenizer = PrunedBPE.load(path)
		manifest = {k: meta[k] for k in ("dataset", "sample", "shard", "dataset_license")}
		manifest.update({
			"tokenizer_source": "PrunedBPE", "tokenizer_sha256": sha256(path),
			"vocab_size": len(tokenizer.visible), "absorb_percent": absorb_percent,
			"eot_id": EOT, "dtype": "<u2",
		})
		# Count the unexpanded BPE pieces so the CSV also covers hidden entries.
		counts = np.zeros(len(tokenizer.pairs), dtype=np.int64)
		train, manifest["train"] = write_split(root, "train", tokenizer, training, counts)
		valid, manifest["validation"] = write_split(root, "validation", tokenizer, validation)
		counts[EOT] = train[EOT]
		created = construction_counts(tokenizer.pairs, counts)
		used = np.asarray(created) - counts
		write_vocabulary(root / "vocabulary.csv", tokenizer, created, used, train, valid)
		(root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
		root.rename(output)


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--source", type=Path, default=ROOT / "data")
	parser.add_argument("--output", type=Path, default=ROOT / "tmp" / "bpe-16k")
	parser.add_argument("--absorb-percent", type=float, default=99.9,
		help="Hide pieces absorbed into larger tokens at least this percentage of the time (default 99.9)")
	args = parser.parse_args()
	if not 0 < args.absorb_percent <= 100:
		parser.error("--absorb-percent must be in (0, 100]")
	build(args.source, args.output, args.absorb_percent)
