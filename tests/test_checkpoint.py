"""Run layout and round-trip tests for checkpoint I/O."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

from silt.checkpoint import CheckpointManager, initialize_model
from silt.config import CheckpointInitialization, TrainingConfig
from silt.generate import sample
from silt.models import LanguageModel
from silt.tokenizers import UnicodeBPE, load_tokenizer, save_tokenizer
from tests import TINY_CONFIG_PATH


class CheckpointTest(unittest.TestCase):
    """Check fitted tokenizers independently of any training data."""

    def test_initialize_from_checkpoint(self) -> None:
        """Load the selected weights without advancing the RNG beyond fresh initialization."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        tokenizer = UnicodeBPE(["甲", "乙"], [])
        run = Path(self.enterContext(TemporaryDirectory())) / "base"
        store = CheckpointManager.create(run, config, tokenizer, {})
        model = initialize_model(config, tokenizer)
        store.save_model(model, name="best", step=3)
        with torch.no_grad():
            model.token_embedding.weight.add_(1)
        store.save_model(model, name="last", step=5)

        torch.manual_seed(7)
        initialize_model(config, tokenizer)
        expected_rng = torch.get_rng_state()
        for name in ("best", "last"):
            config.initialization = CheckpointInitialization(run=run, checkpoint=name)
            torch.manual_seed(7)
            actual = initialize_model(config, tokenizer)
            self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
            self.assertIs(actual.lm_head.weight, actual.token_embedding.weight)
            torch.testing.assert_close(
                actual.state_dict(), store.load_model(name).state_dict()
            )

    def test_reject_incompatible_initialization(self) -> None:
        """Catch semantic mismatches even when every weight has the expected shape."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        tokenizer = UnicodeBPE(["甲", "乙"], [])
        run = Path(self.enterContext(TemporaryDirectory())) / "base"
        CheckpointManager.create(run, config, tokenizer, {})
        config.initialization = CheckpointInitialization(run=run)
        with self.assertRaisesRegex(ValueError, "Tokenizer"):
            initialize_model(config, UnicodeBPE(["乙", "甲"], []))
        config.model.rope_theta *= 2
        with self.assertRaisesRegex(ValueError, "Model configuration"):
            initialize_model(config, tokenizer)

    def test_standalone_tokenizer(self) -> None:
        """Round-trip BPE from its standalone file."""
        docs = ["学习Bücher🙂"] * 3
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            tok = UnicodeBPE.fit({"chat": docs}, vocab_size=320, character_coverage=1)
            save_tokenizer(tok, path)
            restored = load_tokenizer(path)
            self.assertIsInstance(restored, UnicodeBPE)
            self.assertEqual(tok.state_dict(), restored.state_dict())
            self.assertEqual(tok.encode(docs[0]), restored.encode(docs[0]))

    def test_generation_needs_only_model_settings(self) -> None:
        """Training data settings can change without invalidating saved weights."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        tokenizer = UnicodeBPE.fit(
            {"chat": ["甲乙"]}, vocab_size=320, character_coverage=1
        )
        with TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            store = CheckpointManager.create(run, config, tokenizer, {})
            model = LanguageModel(store.model_config, vocab_size=tokenizer.vocab_size)
            store.save_model(model, name="best", step=1)
            (run / "config.json").write_text(
                json.dumps({"model": config.model.model_dump()})
            )
            self.assertEqual(len(sample(run, 1)), 1)

    def test_shared_state(self) -> None:
        """Keep best and last independent while sharing the fitted tokenizer."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_text())
        tokenizer = UnicodeBPE.fit(
            {"chat": ["甲乙"]}, vocab_size=320, character_coverage=1
        )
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
