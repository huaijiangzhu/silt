import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file

from benchmarks.attention import check_parity
from silt.checkpoint import load_checkpoint, save_checkpoint
from silt.config import AutoregressiveConfig
from silt.data import collate_packed_batch
from silt.models import AutoregressiveModel, Transformer
from silt.tokenizers import SpecialToken
from silt.train import summed_loss
from tests import requires_cuda


class AutoregressiveModelTest(unittest.TestCase):
    """Check causal predictions, gradients and checkpoint round trips."""

    def test_transformer_hidden_states(self) -> None:
        """Check the batched hidden states and shared projection."""
        config = AutoregressiveConfig(
            n_layer=1, n_head=2, n_embd=16, context_length=8, dropout=0
        )
        model = AutoregressiveModel(config, vocab_size=10)
        transformer = model.transformer
        self.assertIsInstance(transformer, Transformer)
        rows = torch.tensor([[1, 4, 5], [1, 6, 7]])
        hidden = transformer(model.token_embedding(rows))
        self.assertEqual(hidden.shape, (2, 3, 16))
        torch.testing.assert_close(model(rows), hidden @ model.token_embedding.weight.T)
        torch.testing.assert_close(
            model.next_token_logits(rows[:, :2]), model(rows)[:, 1]
        )

    def test_cpu_rejects_packed_attention(self) -> None:
        """Fail clearly without attempting a different attention algorithm."""
        config = AutoregressiveConfig(
            n_layer=1, n_head=1, n_embd=8, context_length=8, dropout=0
        )
        model = AutoregressiveModel(config, vocab_size=10)
        batch = collate_packed_batch(
            [torch.tensor([1, 4, 2]), torch.tensor([1, 5, 6, 2])]
        )
        with self.assertRaisesRegex(RuntimeError, "Packed attention requires CUDA"):
            model(batch.input_ids, packing=batch.packing)

    def test_lm_head_ablation(self) -> None:
        """Only tied heads route output gradients into the embedding parameter."""
        counts = []
        for tied in (True, False):
            config = AutoregressiveConfig(
                n_layer=1,
                n_head=1,
                n_embd=8,
                context_length=4,
                dropout=0,
                tie_word_embeddings=tied,
            )
            model = AutoregressiveModel(config, vocab_size=6)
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
        config = AutoregressiveConfig(
            n_layer=1, n_head=1, n_embd=8, context_length=4, dropout=0
        )
        self.assertTrue(config.tie_word_embeddings)
        rows = torch.tensor([[1, 4, 5]])
        for tied in (True, False):
            config = config.model_copy(update={"tie_word_embeddings": tied})
            model = AutoregressiveModel(config, vocab_size=6)
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "weights.safetensors"
                save_checkpoint(path, model, 1)
                weights = load_file(path)
                self.assertIn("token_embedding.weight", weights)
                self.assertEqual("lm_head.weight" in weights, not tied)
                clone = AutoregressiveModel(config, vocab_size=6)
                load_checkpoint(path, clone)
                self.assertIs(
                    clone.lm_head.weight is clone.token_embedding.weight, tied
                )
                torch.testing.assert_close(model(rows), clone(rows))
                other = AutoregressiveModel(
                    config.model_copy(update={"tie_word_embeddings": not tied}),
                    vocab_size=6,
                )
                with self.assertRaises((RuntimeError, ValueError)):
                    load_checkpoint(path, other)

    def test_causality(self) -> None:
        """Changing the last token cannot change earlier logits."""
        config = AutoregressiveConfig(
            n_layer=2, n_head=2, n_embd=16, context_length=8, dropout=0
        )
        model = AutoregressiveModel(config, vocab_size=10)
        x = torch.tensor([[SpecialToken.BOS, 4, 5], [SpecialToken.BOS, 4, 6]])
        torch.testing.assert_close(model(x)[0, :2], model(x)[1, :2])

    def test_sequence_boundaries(self) -> None:
        """Reject missing or mismatched packing before tokens can attend across samples."""
        config = AutoregressiveConfig(
            n_layer=1, n_head=1, n_embd=8, context_length=8, dropout=0
        )
        model = AutoregressiveModel(config, vocab_size=10)
        batch = collate_packed_batch([torch.tensor([1, 4, 2]), torch.tensor([1, 5, 2])])
        with self.assertRaises(ValueError):
            model(batch.input_ids)
        with self.assertRaises(ValueError):
            model(batch.input_ids[:-1], packing=batch.packing)
        with self.assertRaises(ValueError):
            model(batch.input_ids.view(2, 2), packing=batch.packing)
        with self.assertRaises(ValueError):
            model.next_token_logits(batch.input_ids)

    @requires_cuda
    def test_packed_gradients(self) -> None:
        """Compare packed FlexAttention with padded SDPA and check sample isolation."""
        config = AutoregressiveConfig(
            n_layer=2, n_head=2, n_embd=64, context_length=8, dropout=0
        )
        samples = [torch.tensor(s) for s in ([1, 4, 2], [1, 5, 6, 7, 2], [8, 2])]
        model = AutoregressiveModel(config, vocab_size=16).cuda()
        check_parity(model, samples)
        batch = collate_packed_batch(samples).to("cuda")
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            objective = summed_loss(model, batch) / batch.num_targets
        objective.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            before = model(batch.input_ids, packing=batch.packing)
            batch.input_ids[0] = 9
            after = model(batch.input_ids, packing=batch.packing)
        torch.testing.assert_close(before[2:], after[2:])
