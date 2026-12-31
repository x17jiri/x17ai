import tempfile
import unittest
from itertools import islice
from pathlib import Path

from prepare_data import batches
from train_tokenizer import (
	FIRST_MERGE, ROOT, VOCAB_SIZE, PrunedBPE, count_tokens, documents, prune, train_bpe,
	write_split,
)


class TokenizerTests(unittest.TestCase):
	def test_active_dictionary_and_document_stream(self):
		t = PrunedBPE.load(ROOT / "tokenizer.json")
		self.assertEqual(len(t.visible), VOCAB_SIZE)
		self.assertEqual(t.encode("<|endoftext|>"), [0])
		self.assertEqual(t.encode("ccording"), t.encode("cc") + t.encode("ording"))
		self.assertEqual(len(t.encode("According")), 1)
		self.assertEqual(len(t.encode("()[]{}")), 6)
		texts = ["According", "f(g(x))", "ccording", "igate", "έ"] * 53
		for source in (texts, iter(texts)):
			self.assertEqual(list(islice(batches(source), 3)), [texts[:256], texts[256:]])
		with tempfile.TemporaryDirectory() as folder:
			root = Path(folder)
			t.save(root / "tokenizer.json")
			counts, split = write_split(root, "validation", t, batches(texts))
			self.assertEqual(counts[0], len(texts))
			meta = {"dtype": "<u2", "eot_id": 0, "validation": split}
			self.assertEqual(list(documents(root, meta, "validation")), list(batches(texts)))

	def test_brackets_are_always_separate(self):
		text = 'x((x)) (()) []{} ()( ).]({1.23})\n'
		bpe = train_bpe([[text] * 50], 512)
		for piece in bpe.get_vocab():
			if any(c in piece for c in "()[]{}"):
				self.assertEqual(len(piece), 1)
		t = PrunedBPE(bpe, set())
		self.assertEqual(t.encode("((x))"), [bpe.token_to_id(c) for c in "((x))"])
		self.assertEqual(t.decode(t.encode(text)), text)

	def test_threshold_refill_and_scaling(self):
		batches = [["abc"] * 999 + ["ab"] + ["xy"] * 20]
		bpe = train_bpe(batches, 300)
		counts = count_tokens(bpe, batches)
		size = FIRST_MERGE + 2
		# 'ab' is absorbed exactly 99.9% of the time. Reuse its slot for 'xy'.
		for scale in (1, 10_000):
			t, _, _ = prune(bpe, counts * scale, size, 99.9)
			self.assertEqual(t.hidden, {bpe.token_to_id("ab")})
			self.assertEqual(len(t.visible), size)
			self.assertEqual(t.encode("ab"), t.encode("a") + t.encode("b"))
			self.assertEqual(len(t.encode("abc")), 1)
			self.assertEqual(len(t.encode("xy")), 1)
		t, _, _ = prune(bpe, counts, size, 100)
		self.assertEqual(t.hidden, set())
		self.assertEqual(len(t.encode("ab")), 1)
		self.assertEqual(len(t.encode("xy")), 2)

	def test_recursive_expansion_and_reload(self):
		batches = [["aaaaaaaa"] * 3 + ["zz"]]
		bpe = train_bpe(batches, 300)
		t, created, used = prune(bpe, count_tokens(bpe, batches), FIRST_MERGE + 2, 100)
		# Each 'aaaa' consumes two copies of 'aa'.
		self.assertEqual(created[bpe.token_to_id("aa")], 12)
		self.assertEqual(used[bpe.token_to_id("aa")], 12)
		with tempfile.TemporaryDirectory() as folder:
			path = Path(folder) / "tokenizer.json"
			t.save(path)
			t = PrunedBPE.load(path)
		self.assertEqual(t.encode("aaaa"), t.encode("a") * 4)
		self.assertEqual(len(t.encode("aaaaaaaa")), 1)
		self.assertEqual(t.encode("<|endoftext|>"), [0])
		docs = ["", "aaaa ☃", "łódź (🎲) [42]", "zz"]
		self.assertEqual(t.decode_batch(t.encode_batch(docs)), docs)
