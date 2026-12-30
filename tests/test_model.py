import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors.torch import load_file
from torch.nn.attention.flex_attention import create_block_mask

from benchmarks.attention import batched_causal_logits, check_parity
from silt.checkpoint import load_checkpoint, save_checkpoint
from silt.config import ModelConfig
from silt.inference.autoregressive import next_token_logits
from silt.models import LanguageModel, Transformer
from silt.objectives import NextTokenPrediction
from silt.tokenizers import SpecialToken
from tests import make_test_batch, requires_cuda


class LanguageModelTest(unittest.TestCase):
    """Check causal predictions, gradients and checkpoint round trips."""

    def test_transformer_hidden_states(self) -> None:
        """Check the batched hidden states and shared projection."""
        config = ModelConfig(
            n_layer=1, n_head=2, n_embd=16, context_length=8, dropout=0
        )
        model = LanguageModel(config, vocab_size=10)
        transformer = model.transformer
        self.assertIsInstance(transformer, Transformer)
        rows = torch.tensor([[1, 4, 5], [1, 6, 7]])
        hidden = transformer(
            model.token_embedding(rows),
            positions_in_sample=torch.arange(3),
            attention_mask=torch.ones(3, 3, dtype=torch.bool).tril(),
        )
        self.assertEqual(hidden.shape, (2, 3, 16))
        torch.testing.assert_close(
            batched_causal_logits(model, rows), hidden @ model.token_embedding.weight.T
        )
        torch.testing.assert_close(
            next_token_logits(model, rows[:, :2]),
            batched_causal_logits(model, rows)[:, 1],
        )

    def test_cpu_rejects_packed_attention(self) -> None:
        """Fail clearly without attempting a different attention algorithm."""
        config = ModelConfig(n_layer=1, n_head=1, n_embd=8, context_length=8, dropout=0)
        model = LanguageModel(config, vocab_size=10)
        batch = make_test_batch([torch.tensor([1, 4, 2]), torch.tensor([1, 5, 6, 2])])
        with (
            patch(
                "silt.objectives.attention_masks.compiled_create_block_mask",
                create_block_mask,
            ),
            self.assertRaisesRegex(RuntimeError, "Packed attention requires CUDA"),
        ):
            NextTokenPrediction(model)(batch)

    def test_lm_head_ablation(self) -> None:
        """Only tied heads route output gradients into the embedding parameter."""
        counts = []
        for tied in (True, False):
            config = ModelConfig(
                n_layer=1,
                n_head=1,
                n_embd=8,
                context_length=4,
                dropout=0,
                tie_word_embeddings=tied,
            )
            model = LanguageModel(config, vocab_size=6)
            counts.append(sum(p.numel() for p in model.parameters()))
            weight = model.token_embedding.weight
            self.assertIsInstance(model.lm_head, torch.nn.Linear)
            self.assertIs(model.lm_head.weight is weight, tied)
            model.lm_head(torch.ones(1, config.n_embd)).sum().backward()
            torch.testing.assert_close(
                model.lm_head.weight.grad, torch.ones_like(weight)
            )
            if tied:
                self.assertIs(weight.grad, model.lm_head.weight.grad)
            else:
                self.assertIsNone(weight.grad)
            # Moving to meta forces parameter replacement even on CPU-only hosts.
            model.to("meta")
            self.assertIs(model.lm_head.weight is model.token_embedding.weight, tied)
        self.assertEqual(counts[1] - counts[0], 6 * config.n_embd)

    def test_head_checkpoint(self) -> None:
        """Save only independent output weights and strictly reload both modes."""
        config = ModelConfig(n_layer=1, n_head=1, n_embd=8, context_length=4, dropout=0)
        self.assertTrue(config.tie_word_embeddings)
        rows = torch.tensor([[1, 4, 5]])
        for tied in (True, False):
            config = config.model_copy(update={"tie_word_embeddings": tied})
            model = LanguageModel(config, vocab_size=6)
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "weights.safetensors"
                save_checkpoint(path, model, 1)
                weights = load_file(path)
                self.assertIn("token_embedding.weight", weights)
                self.assertEqual("lm_head.weight" in weights, not tied)
                clone = LanguageModel(config, vocab_size=6)
                load_checkpoint(path, clone)
                self.assertIs(
                    clone.lm_head.weight is clone.token_embedding.weight, tied
                )
                torch.testing.assert_close(
                    batched_causal_logits(model, rows),
                    batched_causal_logits(clone, rows),
                )
                other = LanguageModel(
                    config.model_copy(update={"tie_word_embeddings": not tied}),
                    vocab_size=6,
                )
                with self.assertRaises((RuntimeError, ValueError)):
                    load_checkpoint(path, other)

    def test_causality(self) -> None:
        """Changing the last token cannot change earlier logits."""
        config = ModelConfig(
            n_layer=2, n_head=2, n_embd=16, context_length=8, dropout=0
        )
        model = LanguageModel(config, vocab_size=10)
        x = torch.tensor([[SpecialToken.BOS, 4, 5], [SpecialToken.BOS, 4, 6]])
        torch.testing.assert_close(
            batched_causal_logits(model, x)[0, :2],
            batched_causal_logits(model, x)[1, :2],
        )

    def test_attention_shapes(self) -> None:
        """Reject mismatched positions, masks and input ranks."""
        config = ModelConfig(n_layer=1, n_head=1, n_embd=8, context_length=8, dropout=0)
        model = LanguageModel(config, vocab_size=10)
        inputs = torch.tensor([[1, 4], [1, 5]])
        mask = torch.ones(2, 2, dtype=torch.bool)
        with self.assertRaises(ValueError):
            model(inputs, positions_in_sample=torch.arange(1), attention_mask=mask)
        with self.assertRaises(ValueError):
            model(inputs, positions_in_sample=torch.arange(2), attention_mask=mask[:1])
        with self.assertRaises(ValueError):
            model(inputs[0], positions_in_sample=torch.arange(2), attention_mask=mask)
        with self.assertRaises(ValueError):
            next_token_logits(model, inputs[0])

    @requires_cuda
    def test_packed_gradients(self) -> None:
        """Compare packed FlexAttention with padded SDPA and check sample isolation."""
        config = ModelConfig(
            n_layer=2, n_head=2, n_embd=64, context_length=8, dropout=0
        )
        samples = [torch.tensor(s) for s in ([1, 4, 2], [1, 5, 6, 7, 2], [8, 2])]
        model = LanguageModel(config, vocab_size=16).cuda()
        check_parity(model, samples)
        batch = make_test_batch(samples).to("cuda")
        model.zero_grad(set_to_none=True)
        objective = NextTokenPrediction(model)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = objective(batch) / batch.num_targets
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            before = objective.prediction_logits(batch)
            batch.input_ids[0] = 9
            after = objective.prediction_logits(batch)
        torch.testing.assert_close(before[2:], after[2:])
