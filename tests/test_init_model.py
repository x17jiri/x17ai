import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file

import init_model as init


SEED = base64.b64encode(bytes(range(48))).decode("ascii")


class InitModelTests(unittest.TestCase):
	def test_split_master(self):
		# Include both signs of exact half-code ties and rounding into a tie.
		ticks = torch.tensor([-98304, -32768, -1, 0, 1, 32767.75, 32768, 98304], dtype=torch.float32)
		codes, rem = init.split_master(ticks / 524288)
		self.assertEqual(codes.tolist(), [-1, 0, 0, 0, 0, 1, 1, 2])
		self.assertEqual(rem.dtype, torch.int16)
		self.assertEqual(codes.dtype, torch.int8)
		self.assertTrue(torch.equal(codes.int() * 65536 + rem, ticks.round().int()))
		self.assertEqual(rem[-1].item(), -32768)

	def test_seed_and_streams(self):
		stream = init.NormalSamples(SEED, 0)
		x, y = stream(16, 16), stream(16, 16)
		self.assertFalse(torch.equal(x, y))
		self.assertTrue(torch.equal(x, init.NormalSamples(SEED, 0)(16, 16)))
		self.assertFalse(torch.equal(x, init.NormalSamples(SEED, 1)(16, 16)))
		with self.assertRaises(ValueError):
			init.NormalSamples("AAAA", 0)

	def test_legacy_integer_seed(self):
		g = torch.Generator(device="cpu").manual_seed(43)
		x = torch.randn(4, 8, generator=g, dtype=torch.float32)
		self.assertTrue(torch.equal(x, init.embedding_samples(42, (4, 8))))
		codes, rem = init.split_master(torch.tensor([0.0625, -0.0625]), legacy=True)
		self.assertEqual(codes.tolist(), [0, 0])
		self.assertEqual(rem.tolist(), [32767, -32768])

	def test_recover_projection_state(self):
		with tempfile.TemporaryDirectory() as tmp, patch.multiple(
			init, MODEL_DIM=32, VOCAB_SIZE=16, F_WIDTH=16, HEAD_DIM=8,
			N_HEADS=4, N_LEARNED_HEADS=2, N_POSITIONAL_HEADS=2,
			ATTN_WIDTH=32, Q_WIDTH=16, KV_WIDTH=48,
		):
			root = Path(tmp) / "model"
			init.init_model(root, 2, SEED)
			self.assertEqual(json.loads((root / "config.json").read_text())["seed"], SEED)
			for branch in ("attn", "ffn"):
				state = root / "layer_0" / branch / "lion"
				original = state.with_name("original")
				state.rename(original)
				init.add_projection_lion(root, branch)
				for path in original.glob("*.safetensors"):
					before = load_file(path)[path.stem]
					after = load_file(state / path.name)[path.stem]
					self.assertTrue(torch.equal(before, after), path)
					if path.stem.endswith("_remainder"):
						self.assertGreater(after.count_nonzero().item(), 0)
