import unittest
from functools import partial
from unittest.mock import call, patch

import torch

from silt.config import AutoregressiveConfig
from silt.data import (
    DocumentDataset,
    TrainingCollator,
    batch_validation_samples,
    collate_packed_batch,
    pack_sequences,
)
from silt.tokenizers import SpecialToken, UnicodeBPE


class DataLoaderTest(unittest.TestCase):
    """Check collation, batch order and epoch selection."""

    def test_collate_packed_batch(self) -> None:
        """Check independent shifts, positions and offsets for two different sample lengths."""
        samples = [
            torch.tensor([SpecialToken.BOS, 4, 5, SpecialToken.EOS]),
            torch.tensor([SpecialToken.BOS, 6, SpecialToken.EOS]),
        ]
        batch = collate_packed_batch(samples)
        self.assertEqual(batch.input_ids.tolist(), [1, 4, 5, 1, 6])
        self.assertEqual(batch.target_ids.tolist(), [4, 5, 2, 6, 2])
        self.assertEqual(batch.packing.position_ids.tolist(), [0, 1, 2, 0, 1])
        self.assertEqual(batch.packing.sample_offsets.tolist(), [0, 3, 5])

    def test_packed_causality(self) -> None:
        """Restart the causal mask at the start of every sample, including singletons."""
        batch = collate_packed_batch(
            [torch.tensor([1, 4, 2]), torch.tensor([1, 5, 6, 2]), torch.tensor([1, 2])]
        )
        indices = torch.arange(6)
        allowed = batch.packing.allows_attention(indices[:, None], indices[None, :])
        expected = torch.block_diag(
            *(torch.ones(n, n, dtype=torch.bool).tril() for n in (2, 3, 1))
        )
        torch.testing.assert_close(allowed, expected)

    def test_validation_batches(self) -> None:
        """Keep the partial tail and reproduce the same groups on every pass."""
        dataset = DocumentDataset(
            ["ab", "c", "de", "fgh"], UnicodeBPE(list("abcdefgh"), [])
        )
        for _ in range(2):
            batches = batch_validation_samples(
                dataset, max_targets_per_sample=4, tokens_per_batch=5
            )
            self.assertEqual([b.target_ids.numel() for b in batches], [5, 3, 4])
        with self.assertRaises(ValueError):
            next(
                batch_validation_samples(
                    dataset, max_targets_per_sample=4, tokens_per_batch=3
                )
            )

    def test_independent_validation_passes(self) -> None:
        """Starting another pass must not reset or advance an existing iterator."""
        tokenizer = UnicodeBPE(list("abcdef"), [])
        make_batches = partial(
            batch_validation_samples,
            DocumentDataset(["abc", "def"], tokenizer),
            max_targets_per_sample=2,
            tokens_per_batch=4,
        )
        first = make_batches()
        second = make_batches()
        for text in ("abc", "def"):
            expected = tokenizer.encode(text)[1:]
            self.assertEqual(next(first).target_ids.tolist(), expected)
            self.assertEqual(next(second).target_ids.tolist(), expected)
        self.assertIsNone(next(first, None))
        self.assertIsNone(next(second, None))

    def test_validation_encodes_on_demand(self) -> None:
        """An exact batch boundary must not request the next validation row."""
        tokenizer = UnicodeBPE(list("abcdef"), [])
        with patch.object(tokenizer, "encode", wraps=tokenizer.encode) as encode:
            make_batches = partial(
                batch_validation_samples,
                DocumentDataset(["abc", "d", "ef"], tokenizer),
                max_targets_per_sample=2,
                tokens_per_batch=4,
            )
            batches = make_batches()
            encode.assert_not_called()
            self.assertEqual(next(batches).target_ids.numel(), 4)
            encode.assert_called_once_with("abc")
            self.assertEqual([b.target_ids.numel() for b in batches], [4, 1])
            self.assertEqual(
                encode.call_args_list, [call("abc"), call("d"), call("ef")]
            )
            encode.reset_mock()
            self.assertEqual(next(make_batches()).target_ids.numel(), 4)
            encode.assert_called_once_with("abc")

    def test_pack_across_documents_and_context_boundaries(self) -> None:
        """The last target of a cut becomes the next segment's first input."""
        docs = [torch.tensor([1, 4, 2]), torch.tensor([1, 5, 6, 7, 8, 9, 2])]
        packed = pack_sequences(docs, context_length=4, max_targets_per_sample=3)
        model = AutoregressiveConfig(
            n_layer=1, n_head=1, n_embd=16, dropout=0, context_length=4
        )
        collate = TrainingCollator(model, vocab_size=10, seed=0)
        batch = collate([("a", group) for group in packed])
        self.assertEqual(batch.input_ids.tolist(), [1, 4, 1, 5, 6, 7, 8, 9])
        self.assertEqual(batch.target_ids.tolist(), [4, 2, 5, 6, 7, 8, 9, 2])
        self.assertEqual(batch.packing.sample_offsets.tolist(), [0, 2, 4, 7, 8])
        self.assertEqual(batch.packing.position_ids.tolist(), [0, 1, 0, 1, 0, 1, 2, 0])
        self.assertEqual(batch.tokens_by_source, {"a": 8})
        self.assertNotIn(SpecialToken.BOS, batch.target_ids)
        self.assertEqual(batch.target_ids.tolist().count(SpecialToken.EOS), 2)
