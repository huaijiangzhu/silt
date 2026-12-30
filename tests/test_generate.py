import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from benchmarks.attention import batched_causal_logits
from silt.checkpoint import CheckpointManager
from silt.config import ModelConfig, TrainingConfig
from silt.generate import sample
from silt.inference.autoregressive import generate_tokens, next_token_logits
from silt.models import LanguageModel
from silt.tokenizers import UnicodeBPE
from tests import TINY_CONFIG_PATH


class GenerationTest(unittest.TestCase):
    """Check next-token generation and checkpoint selection."""

    def test_sample_checkpoint_selection(self) -> None:
        """Generate from either snapshot using the run's fitted tokenizer."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.model = ModelConfig(
            n_layer=1, n_head=1, n_embd=8, context_length=4, dropout=0
        )
        tokenizer = UnicodeBPE(list("ab"), [])
        model = LanguageModel(config.model, vocab_size=tokenizer.vocab_size)
        with TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            store = CheckpointManager.create(run, config, tokenizer, {})
            store.save_model(model, name="best", step=1)
            self.assertEqual(len(sample(run, 2)), 2)
            with self.assertRaises(FileNotFoundError):
                sample(run, 2, checkpoint="last")
            store.save_model(model, name="last", step=2)
            self.assertEqual(len(sample(run, 2, checkpoint="last")), 2)

    def test_generation_logits(self) -> None:
        """Match batched next-token scores for single and batched growing prefixes."""
        config = ModelConfig(
            n_layer=1, n_head=2, n_embd=16, context_length=4, dropout=0.1
        )
        model = LanguageModel(config, vocab_size=10).eval()
        prefixes = torch.tensor([[1, 4, 5, 6], [1, 7, 8, 9]])
        for size in (1, 2):
            for length in range(1, 5):
                inputs = prefixes[:size, :length]
                torch.testing.assert_close(
                    next_token_logits(model, inputs),
                    batched_causal_logits(model, inputs)[:, -1],
                )

    def test_no_split_utf8(self) -> None:
        """Leave room for all continuation bytes before the context limit."""
        tokenizer = UnicodeBPE(list("abcd"), [])
        config = ModelConfig(
            n_layer=1, n_head=1, n_embd=8, context_length=12, dropout=0
        )
        model = LanguageModel(config, vocab_size=tokenizer.vocab_size).eval()
        ids = generate_tokens(model, 16, 1.0)
        for row in ids[:, 1:].tolist():
            self.assertNotIn("\ufffd", tokenizer.decode(row))
