"""Run layout and compatibility tests for checkpoint I/O."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

from silt.checkpoint import CheckpointManager, save_checkpoint
from silt.config import AutoregressiveConfig, TrainingConfig
from silt.models import LanguageModel
from silt.tokenizers import UnicodeBPE, load_tokenizer, save_tokenizer


class CheckpointTest(unittest.TestCase):
    """Check fitted tokenizers independently of any training data."""

    def test_standalone_tokenizer(self) -> None:
        """Round-trip BPE from its standalone file."""
        docs = ["学习Bücher🙂"] * 3
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            tok = UnicodeBPE.fit(docs, vocab_size=320, character_coverage=1)
            save_tokenizer(tok, path)
            restored = load_tokenizer(path)
            self.assertIsInstance(restored, UnicodeBPE)
            self.assertEqual(tok.state_dict(), restored.state_dict())
            self.assertEqual(tok.encode(docs[0]), restored.encode(docs[0]))

    def test_legacy_character_decoder(self) -> None:
        """Preserve character ID order, grapheme clusters and EOS in old runs."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            state = {"type": "character", "chars": ["乙", "甲", "👩‍💻"]}
            path.write_text(json.dumps(state))
            decoder = load_tokenizer(path)
            self.assertEqual(decoder.vocab_size, 7)
            self.assertEqual(decoder.decode([1, 5, 4, 3, 6, 2, 4]), "甲乙👩‍💻")

    def test_shared_state(self) -> None:
        """Keep best and last independent while sharing the fitted tokenizer."""
        path = Path(__file__).resolve().parents[1] / "configs/tiny.json"
        config = TrainingConfig.model_validate_json(path.read_text())
        tokenizer = UnicodeBPE.fit(["甲乙"], vocab_size=320, character_coverage=1)
        with TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            store = CheckpointManager.create(run, config, tokenizer, {})
            model = LanguageModel(store.model_config, vocab_size=tokenizer.vocab_size)
            store.save_model(model, name="best", step=2)
            with torch.no_grad():
                model.lm_head.weight.add_(1)
            store.save_model(model, name="last", step=3)
            with self.assertRaises(FileExistsError):
                CheckpointManager.create(run, config, tokenizer, {})
            (run / "metadata.json").unlink()
            loaded = CheckpointManager(run)
            self.assertEqual(loaded.tokenizer.encode("甲乙"), tokenizer.encode("甲乙"))
            best = loaded.load_model()
            last = loaded.load_model("last")
            torch.testing.assert_close(best.lm_head.weight + 1, last.lm_head.weight)
            with safe_open(
                run / "checkpoints/last.safetensors", framework="pt"
            ) as file:
                self.assertEqual(file.metadata()["step"], "3")
                self.assertNotIn("lm_head.weight", file.keys())
            with self.assertRaises(ValueError):
                loaded.load_model("../best")
            (run / "tokenizer.json").unlink()
            with self.assertRaises(FileNotFoundError):
                CheckpointManager(run)

    def test_inline_bpe(self) -> None:
        """Load BPE runs from before the separate tokenizer file."""
        tok = UnicodeBPE.fit(["abc"] * 2, vocab_size=270, character_coverage=1)
        config = AutoregressiveConfig(
            n_layer=1,
            n_head=1,
            n_embd=8,
            context_length=4,
            dropout=0,
        )
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            state = {
                "config": {
                    **config.model_dump(exclude={"type"}),
                    "vocab_size": tok.vocab_size,
                },
                "tokenizer": tok.state_dict(),
            }
            (run / "config.json").write_text(json.dumps(state))
            save_checkpoint(
                run / "best.safetensors",
                LanguageModel(config, vocab_size=tok.vocab_size),
                1,
            )
            store = CheckpointManager(run)
            self.assertEqual(store.tokenizer.encode("abc"), tok.encode("abc"))
            self.assertEqual(store.load_model().lm_head.weight.shape[0], tok.vocab_size)
