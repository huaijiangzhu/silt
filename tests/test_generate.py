import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from config import LanguageModelConfig
from generate import sample
from model import LanguageModel
from train import save_checkpoint


class GenerationTest(unittest.TestCase):
    """Check next-token generation and checkpoint selection."""

    def test_sample_checkpoint_selection(self) -> None:
        """Check the default and final weights can generate independently."""
        config = LanguageModelConfig(
            n_layer=1, n_head=1, n_embd=8, context_length=4, dropout=0, vocab_size=6
        )
        model = LanguageModel(config)
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "config.json").write_text(
                json.dumps({"config": config.model_dump(), "chars": ["a", "b"]})
            )
            save_checkpoint(run / "best.safetensors", model, 1)
            self.assertEqual(len(sample(run, 2)), 2)
            with self.assertRaises(FileNotFoundError):
                sample(run, 2, checkpoint="last")
            save_checkpoint(run / "last.safetensors", model, 2)
            self.assertEqual(len(sample(run, 2, checkpoint="last")), 2)

    def test_legacy_weights(self) -> None:
        """Generate the same samples from flat and namespaced checkpoints."""
        config = LanguageModelConfig(
            n_layer=1, n_head=1, n_embd=8, context_length=4, dropout=0, vocab_size=6
        )
        model = LanguageModel(config)
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            run = Path(tmp)
            legacy_config = config.model_dump(exclude={"tie_word_embeddings"})
            (run / "config.json").write_text(
                json.dumps({"config": legacy_config, "chars": ["a", "b"]})
            )
            save_checkpoint(run / "last.safetensors", model, 2)
            torch.manual_seed(42)
            expected = sample(run, 8, checkpoint="last")
            legacy = dict(model.transformer.state_dict())
            legacy["token.weight"] = legacy.pop("token_embedding.weight")
            legacy["pos.weight"] = legacy.pop("position_embedding.weight")
            for prefix in ("", "transformer."):
                weights = {prefix + key: value for key, value in legacy.items()}
                save_file(weights, run / "best.safetensors")
                torch.manual_seed(42)
                self.assertEqual(sample(run, 8), expected)

    def test_generation_logits(self) -> None:
        """Match batched next-token scores for single and batched growing prefixes."""
        config = LanguageModelConfig(
            n_layer=1, n_head=2, n_embd=16, context_length=4, dropout=0.1, vocab_size=10
        )
        model = LanguageModel(config).eval()
        prefixes = torch.tensor([[1, 4, 5, 6], [1, 7, 8, 9]])
        for size in (1, 2):
            for length in range(1, 5):
                inputs = prefixes[:size, :length]
                torch.testing.assert_close(
                    model.next_token_logits(inputs), model(inputs)[:, -1]
                )
