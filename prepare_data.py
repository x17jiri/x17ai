#!/usr/bin/env python3
"""Encode the original FineWeb-Edu splits with the pinned 16K dictionary."""

import argparse
import hashlib
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
import requests

from train_tokenizer import PrunedBPE, ROOT, VOCAB_SIZE, sha256, write_corpus

DATASET = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu"
SHARD = DATASET + "/resolve/main/sample/10BT/000_00000.parquet"
# Read just the first 110 row groups and the Parquet metadata. Pin the source bytes.
INPUTS = {
	"footer.parquet": (SHARD, "-3145728", "3c49b171ed46ef86fcd37d0c7db7597466b36ce2d62d4970f68b65db3f93cf05"),
	"first110.parquet": (SHARD, "0-327115679", "44c0ddf51d873549f5ea51d6522cad7682201f22423a31d27888c5f4444f0a9e"),
}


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


def documents(source):
	"""Unique nonempty documents in the pinned shard's original order."""
	metadata = pq.read_metadata(source / "footer.parquet")
	reader = pq.ParquetFile(source / "first110.parquet", metadata=metadata)
	seen_urls, seen_text = set(), set()
	for batch in reader.iter_batches(256, row_groups=list(range(110)), columns=["url", "text"]):
		for url, text in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
			key = hashlib.sha256(" ".join(text.split()).encode()).digest()
			if url in seen_urls or key in seen_text or not text.strip():
				continue
			seen_urls.add(url)
			seen_text.add(key)
			yield text


def batches(documents):
	stream = iter(documents)
	while batch := list(islice(stream, 256)):
		yield batch


def prepare(output, source):
	if output.exists():
		raise FileExistsError(f"{output} already exists. Choose a fresh --output directory.")
	tokenizer = PrunedBPE.load(ROOT / "tokenizer.json")
	if len(tokenizer.visible) != VOCAB_SIZE:
		raise ValueError("The pinned tokenizer does not match VOCAB_SIZE")
	fetch(source)

	# Preserve the exact held-out and training documents used to fit this BPE.
	# The old fixed-token splits skipped a few documents at each tail. These
	# are zero-based offsets after URL and text deduplication.
	stream = documents(source)
	skip = {933, 938, 939, 940, 941, 943, 944, 92718, 92719, 92721}
	selected = (text for i, text in enumerate(islice(stream, 92724)) if i not in skip)
	validation = list(islice(selected, 939))
	meta = {"dataset": DATASET, "sample": "sample-10BT", "shard": SHARD, "dataset_license": "ODC-By 1.0"}
	write_corpus(output, meta, tokenizer, 99.9, batches(selected), batches(validation))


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
