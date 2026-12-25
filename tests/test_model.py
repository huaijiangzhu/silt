import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from benchmark import check_parity
from config import LanguageModelConfig
from dataloader import collate_packed_batch
from model import LanguageModel, Transformer
from tokenizer import SpecialToken
from train import loss


class LanguageModelTest(unittest.TestCase):
    """Check causal predictions, gradients and checkpoint compatibility."""

    def test_transformer_hidden_states(self) -> None:
        """Check both input shapes and the shared projection without an extra head."""
        config = LanguageModelConfig(
            n_layer=1, n_head=2, n_embd=16, context_length=8, dropout=0, vocab_size=10
        )
        model = LanguageModel(config)
        backbone = model.transformer
        self.assertIsInstance(backbone, Transformer)
        rows = torch.tensor([[1, 4, 5], [1, 6, 7]])
        hidden = backbone(rows)
        self.assertEqual(hidden.shape, (2, 3, 16))
        torch.testing.assert_close(
            model(rows), hidden @ backbone.token_embedding.weight.T
        )
        batch = collate_packed_batch(
            [torch.tensor([1, 4, 5, 2]), torch.tensor([1, 6, 2])]
        )
        packed = backbone(batch.input_ids, packing=batch.packing)
        self.assertEqual(packed.shape, (5, 16))
        torch.testing.assert_close(packed, torch.cat([hidden[0], hidden[1, :2]]))

    def test_tied_lm_head(self) -> None:
        """An output-only backward pass must send gradients to the input embedding table."""
        config = LanguageModelConfig(
            n_layer=1, n_head=1, n_embd=8, context_length=4, dropout=0, vocab_size=6
        )
        model = LanguageModel(config)
        weight = model.transformer.token_embedding.weight
        hidden = torch.ones(1, config.n_embd)
        model.tied_lm_head(hidden).sum().backward()
        torch.testing.assert_close(weight.grad, torch.ones_like(weight))
        keys = [
            key
            for key, value in model.state_dict().items()
            if value.shape == weight.shape
        ]
        self.assertEqual(keys, ["transformer.token_embedding.weight"])

    def test_causality_padding_and_checkpoint(self) -> None:
        """Load legacy block_size metadata and verify causal logits and loss."""
        config = LanguageModelConfig.model_validate(
            {
                "n_layer": 2,
                "n_head": 2,
                "n_embd": 16,
                "block_size": 8,
                "dropout": 0.0,
                "vocab_size": 10,
            }
        )
        model = LanguageModel(config)
        x = torch.tensor([[SpecialToken.BOS, 4, 5], [SpecialToken.BOS, 4, 6]])
        y = torch.tensor([[4, 5, SpecialToken.EOS], [4, 6, SpecialToken.EOS]])
        torch.testing.assert_close(model(x)[0, :2], model(x)[1, :2])

        batch = collate_packed_batch([torch.cat((a, b[-1:])) for a, b in zip(x, y)])
        torch.testing.assert_close(
            model(batch.input_ids, packing=batch.packing), model(x).flatten(0, 1)
        )
        loss(model, batch).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.safetensors"
            save_file(model.state_dict(), path)
            clone = LanguageModel(config)
            clone.load_state_dict(load_file(path))
            torch.testing.assert_close(model(x), clone(x))

    def test_sequence_boundaries(self) -> None:
        """Reject missing or mismatched packing before tokens can attend across samples."""
        config = LanguageModelConfig(
            n_layer=1, n_head=1, n_embd=8, context_length=8, dropout=0, vocab_size=10
        )
        model = LanguageModel(config)
        batch = collate_packed_batch([torch.tensor([1, 4, 2]), torch.tensor([1, 5, 2])])
        with self.assertRaises(ValueError):
            model(batch.input_ids)
        with self.assertRaises(ValueError):
            model(batch.input_ids[:-1], packing=batch.packing)
        with self.assertRaises(ValueError):
            model(batch.input_ids.view(2, 2), packing=batch.packing)
        with self.assertRaises(ValueError):
            model.next_token_logits(batch.input_ids)

    def test_packed_gradients(self) -> None:
        """Compare unequal segments and a single-token tail with padded SDPA."""
        config = LanguageModelConfig(
            n_layer=2, n_head=2, n_embd=64, context_length=8, dropout=0, vocab_size=16
        )
        samples = [torch.tensor(s) for s in ([1, 4, 2], [1, 5, 6, 7, 2], [8, 2])]
        model = LanguageModel(config)
        check_parity(model, samples)
        batch = collate_packed_batch(samples)
        before = model(batch.input_ids, packing=batch.packing)
        batch.input_ids[0] = 9
        torch.testing.assert_close(
            before[2:], model(batch.input_ids, packing=batch.packing)[2:]
        )
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            check_parity(model.cuda(), samples)
