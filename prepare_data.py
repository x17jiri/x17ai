#!/usr/bin/env python3
"""Build a 32K SmolLM2 tokenizer and two fixed-size FineWeb-Edu token streams."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import requests
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
DATASET = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu"
SHARD = DATASET + "/resolve/main/sample/10BT/000_00000.parquet"
TOKENIZER = "https://huggingface.co/HuggingFaceTB/SmolLM2-360M/resolve/main/tokenizer.json"
VOCAB_SIZE = 32768
EOT = 0
# Read just the first 110 row groups and the Parquet metadata. Pin the source bytes.
INPUTS = {
	"tokenizer.json": (TOKENIZER, None, "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"),
	"footer.parquet": (SHARD, "-3145728", "3c49b171ed46ef86fcd37d0c7db7597466b36ce2d62d4970f68b65db3f93cf05"),
	"first110.parquet": (SHARD, "0-327115679", "44c0ddf51d873549f5ea51d6522cad7682201f22423a31d27888c5f4444f0a9e"),
}


def sha256(path):
	with path.open("rb") as f:
		return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(directory):
	for name, (url, byte_range, digest) in INPUTS.items():
		path = directory / name
		if path.exists():
			if sha256(path) != digest:
				raise ValueError(f"Unexpected source contents in {path}")
			continue
		headers = {"Range": "bytes=" + byte_range} if byte_range else {}
		# An interrupted transfer must not leave a partial file in the cache.
		with TemporaryDirectory(dir=directory) as tmp:
			download = Path(tmp) / name
			with requests.get(url, headers=headers, stream=True, timeout=90) as response:
				response.raise_for_status()
				if byte_range and response.status_code != 206:
					raise ValueError("Source did not honor the Parquet byte range")
				with download.open("xb") as out:
					for chunk in response.iter_content(1 << 20):
						out.write(chunk)
			if sha256(download) != digest:
				raise ValueError(f"Unexpected source contents from {url}")
			download.rename(path)


def make_tokenizer(source, output):
	data = json.loads(source.read_text())
	model = data["model"]
	vocab = {s: i for s, i in model["vocab"].items() if i < VOCAB_SIZE}
	merges = [pair for pair in model["merges"] if "".join(pair.split(" ")) in vocab]
	if len(merges) != VOCAB_SIZE - 252 or merges != model["merges"][:len(merges)]:
		raise ValueError("Expected the first 32,516 BPE merges")
	model.update(vocab=vocab, merges=merges)
	output.write_text(json.dumps(data, ensure_ascii=False) + "\n")
	tokenizer = Tokenizer.from_file(str(output))
	if tokenizer.get_vocab_size() != VOCAB_SIZE or tokenizer.token_to_id("<|endoftext|>") != EOT:
		raise ValueError("Unexpected vocabulary or end-of-text ID")
	return tokenizer


def documents(source, tokenizer):
	metadata = pq.read_metadata(source / "footer.parquet")
	reader = pq.ParquetFile(source / "first110.parquet", metadata=metadata)
	seen_urls, seen_text = set(), set()
	special = set(tokenizer.get_added_tokens_decoder())
	for batch in reader.iter_batches(256, row_groups=list(range(110)), columns=["url", "text"]):
		texts = []
		for url, text in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
			key = hashlib.sha256(" ".join(text.split()).encode()).digest()
			if url in seen_urls or key in seen_text or not text.strip():
				continue
			seen_urls.add(url)
			seen_text.add(key)
			texts.append(text)
		encoded = tokenizer.encode_batch_fast(texts, add_special_tokens=False)
		ids = [e.ids for e in encoded]
		# The original byte alphabet is incomplete. Keep only lossless examples.
		for text, tokens, decoded in zip(texts, ids, tokenizer.decode_batch(ids, skip_special_tokens=False)):
			if text == decoded and special.isdisjoint(tokens):
				tokens.append(EOT)
				yield tokens
	raise ValueError("Insufficient documents for requested split sizes")


def exact_documents(stream, remaining):
	# Leave enough room to fill the tail with a subset of whole documents.
	while remaining > 8192:
		doc = next(stream)
		if len(doc) <= remaining - 4096:
			yield doc
			remaining -= len(doc)
	# Each reachable length points to the last document in one solution.
	reachable = {0: None}
	while remaining not in reachable:
		doc = next(stream)
		for size in list(reachable):
			if size + len(doc) <= remaining:
				reachable.setdefault(size + len(doc), doc)
	tail = []
	while remaining:
		doc = reachable[remaining]
		tail.append(doc)
		remaining -= len(doc)
	yield from reversed(tail)


def write_split(root, name, count, stream):
	directory = root / name
	directory.mkdir()
	path = directory / "0000.bin"
	total = docs = 0
	with path.open("xb") as f:
		for doc in exact_documents(stream, count):
			f.write(np.asarray(doc, dtype="<u2").tobytes())
			total += len(doc)
			docs += 1
			if docs % 10000 == 0:
				print(f"{name} {docs:,} documents, {total:,} tokens", flush=True)
	tokens = np.memmap(path, dtype="<u2", mode="r")
	if len(tokens) != count or tokens.max() >= VOCAB_SIZE or tokens[-1] != EOT:
		raise ValueError(f"Invalid token stream in {path}")
	if np.count_nonzero(tokens == EOT) != docs:
		raise ValueError(f"Incorrect number of document boundaries in {path}")
	print(f"Finished {name} with {docs:,} documents and {total:,} tokens", flush=True)
	return {"file": str(path.relative_to(root)), "tokens": total, "documents": docs, "sha256": sha256(path)}


def prepare(output, source):
	if output.exists():
		raise FileExistsError(f"{output} already exists. Choose a fresh --output directory.")
	output.parent.mkdir(parents=True, exist_ok=True)
	with TemporaryDirectory(dir=output.parent) as tmp:
		root = Path(tmp)
		fetch(source)
		tokenizer = make_tokenizer(source / "tokenizer.json", root / "tokenizer.json")
		stream = documents(source, tokenizer)
		manifest = {
			"dataset": DATASET, "sample": "sample-10BT", "shard": SHARD,
			"dataset_license": "ODC-By 1.0", "tokenizer_source": TOKENIZER,
			"tokenizer_license": "Apache-2.0", "tokenizer_sha256": sha256(root / "tokenizer.json"),
			"vocab_size": VOCAB_SIZE, "eot_id": EOT, "dtype": "<u2",
			"validation": write_split(root, "validation", 1_000_000, stream),
			"train": write_split(root, "train", 100_000_000, stream),
		}
		(root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
		root.rename(output)


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--output", type=Path, default=ROOT / "data")
	parser.add_argument("--source-dir", type=Path, help="Cache and reuse the downloaded source files")
	args = parser.parse_args()
	if args.source_dir:
		args.source_dir.mkdir(parents=True, exist_ok=True)
		prepare(args.output, args.source_dir)
	else:
		with TemporaryDirectory() as source:
			prepare(args.output, Path(source))
