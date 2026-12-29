import unittest
from unittest.mock import call, patch

import torch

from silt.data import (
    PackedDataset,
    SourceGroup,
    WeightedSampler,
    build_next_token_batch,
    pack_documents,
)
from silt.tokenizers import SpecialToken, UnicodeBPE
from tests import make_test_batch


class DataLoaderTest(unittest.TestCase):
    """Check collation, batch order and source selection."""

    def test_build_next_token_batch(self) -> None:
        """Pair tokens within each sample and count all targets from each source."""
        samples = [
            torch.tensor([SpecialToken.BOS, 4, 5, SpecialToken.EOS]),
            torch.tensor([SpecialToken.BOS, 6, SpecialToken.EOS]),
        ]
        batch = build_next_token_batch(
            [SourceGroup(0, "a", samples[:1]), SourceGroup(1, "b", samples[1:])]
        )
        self.assertEqual(batch.tokens_by_source, {"a": 3, "b": 2})
        self.assertEqual(batch.input_ids.tolist(), [1, 4, 5, 1, 6])
        self.assertEqual(batch.target_ids.tolist(), [4, 5, 2, 6, 2])
        self.assertEqual(batch.packing.position_ids.tolist(), [0, 1, 2, 0, 1])
        self.assertEqual(batch.packing.sample_offsets.tolist(), [0, 3, 5])

    def test_packed_causality(self) -> None:
        """Restart the causal mask at the start of every sample, including singletons."""
        batch = make_test_batch(
            [torch.tensor([1, 4, 2]), torch.tensor([1, 5, 6, 2]), torch.tensor([1, 2])]
        )
        indices = torch.arange(6)
        allowed = batch.packing.allows_attention(indices[:, None], indices[None, :])
        expected = torch.block_diag(
            *(torch.ones(n, n, dtype=torch.bool).tril() for n in (2, 3, 1))
        )
        torch.testing.assert_close(allowed, expected)

    def test_only_advance_selected_source(self) -> None:
        """Sampler indices select sources in insertion order. Each keeps its cursor."""
        texts = {"b": list("abcd"), "a": list("efgh")}
        tokenizer = UnicodeBPE(list("abcdefgh"), [])
        sampler = WeightedSampler([1, 1], seed=12, num_samples=4)
        dataset = PackedDataset(
            sources={name: (rows, range(len(rows))) for name, rows in texts.items()},
            source_sampler=sampler,
            tokenizer=tokenizer,
            context_length=2,
            max_targets_per_sample=2,
            split_to_fit=True,
        )
        remaining = {name: iter(rows) for name, rows in texts.items()}
        groups = list(dataset)
        self.assertEqual({group.source for group in groups}, set(texts))
        for index, (source_index, group) in enumerate(
            zip(sampler, groups, strict=True)
        ):
            name = tuple(texts)[source_index]
            self.assertEqual((group.index, group.source), (index, name))
            self.assertEqual(
                group.samples[0].tolist(), tokenizer.encode(next(remaining[name]))
            )

    def test_exhausted_source(self) -> None:
        """A requested draw from an exhausted source must fail with its name."""
        dataset = PackedDataset(
            sources={"a": (["x"], range(1))},
            source_sampler=WeightedSampler([1], seed=12, num_samples=2),
            tokenizer=UnicodeBPE(["x"], []),
            context_length=2,
            max_targets_per_sample=2,
            split_to_fit=True,
        )
        with self.assertRaisesRegex(ValueError, "Source 'a' was exhausted"):
            list(dataset)

    def test_validation_batches(self) -> None:
        """Keep the partial tail and reproduce the same groups on every pass."""
        packed = PackedDataset(
            sources={"test": (["ab", "c", "de", "fgh"], range(4))},
            tokenizer=UnicodeBPE(list("abcdefgh"), []),
            max_targets_per_sample=4,
            split_to_fit=False,
            context_length=5,
        )
        for _ in range(2):
            self.assertEqual(
                [sum(len(s) - 1 for s in group.samples) for group in packed],
                [5, 3, 4],
            )
        with self.assertRaises(ValueError):
            next(
                pack_documents(
                    [],
                    max_targets_per_sample=4,
                    split_to_fit=False,
                    context_length=3,
                )
            )

    def test_independent_validation_passes(self) -> None:
        """Starting another pass must not reset or advance an existing iterator."""
        tokenizer = UnicodeBPE(list("abcdef"), [])
        packed = PackedDataset(
            sources={"test": (["abc", "def"], range(2))},
            tokenizer=tokenizer,
            max_targets_per_sample=2,
            split_to_fit=False,
            context_length=4,
        )
        first = iter(packed)
        second = iter(packed)
        for text in ("abc", "def"):
            expected = tokenizer.encode(text)[1:]
            self.assertEqual(
                build_next_token_batch([next(first)]).target_ids.tolist(), expected
            )
            self.assertEqual(
                build_next_token_batch([next(second)]).target_ids.tolist(), expected
            )
        self.assertIsNone(next(first, None))
        self.assertIsNone(next(second, None))

    def test_validation_encodes_on_demand(self) -> None:
        """An exact batch boundary must not request the next validation row."""
        tokenizer = UnicodeBPE(list("abcdef"), [])
        with patch.object(tokenizer, "encode", wraps=tokenizer.encode) as encode:
            packed = PackedDataset(
                sources={"test": (["abc", "d", "ef"], range(3))},
                tokenizer=tokenizer,
                max_targets_per_sample=2,
                split_to_fit=False,
                context_length=4,
            )
            batches = iter(packed)
            encode.assert_not_called()
            self.assertEqual(
                build_next_token_batch([next(batches)]).target_ids.numel(), 4
            )
            encode.assert_called_once_with("abc")
            self.assertEqual(
                [sum(len(sample) - 1 for sample in group.samples) for group in batches],
                [4, 1],
            )
            self.assertEqual(
                encode.call_args_list, [call("abc"), call("d"), call("ef")]
            )
            encode.reset_mock()
            self.assertEqual(
                build_next_token_batch([next(iter(packed))]).target_ids.numel(), 4
            )
            encode.assert_called_once_with("abc")

    def test_pack_across_documents_and_context_boundaries(self) -> None:
        """The last target of a cut becomes the next segment's first input."""
        docs = [torch.tensor([1, 4, 2]), torch.tensor([1, 5, 6, 7, 8, 9, 2])]
        packed = pack_documents(
            docs, context_length=4, max_targets_per_sample=3, split_to_fit=True
        )
        batch = build_next_token_batch(
            SourceGroup(i, "a", samples) for i, samples in enumerate(packed)
        )
        self.assertEqual(batch.input_ids.tolist(), [1, 4, 1, 5, 6, 7, 8, 9])
        self.assertEqual(batch.target_ids.tolist(), [4, 2, 5, 6, 7, 8, 9, 2])
        self.assertEqual(batch.packing.sample_offsets.tolist(), [0, 2, 4, 7, 8])
        self.assertEqual(batch.packing.position_ids.tolist(), [0, 1, 0, 1, 0, 1, 2, 0])
        self.assertEqual(batch.tokens_by_source, {"a": 8})
        self.assertNotIn(SpecialToken.BOS, batch.target_ids)
        self.assertEqual(batch.target_ids.tolist().count(SpecialToken.EOS), 2)

    def test_split_to_fit(self) -> None:
        """Cut at a group boundary only when requested and never lose a target."""
        docs = [torch.arange(181), torch.arange(101)]
        for split, expected in [(True, [[180, 76], [24]]), (False, [[180], [100]])]:
            groups = list(
                pack_documents(
                    docs,
                    context_length=256,
                    max_targets_per_sample=256,
                    split_to_fit=split,
                )
            )
            self.assertEqual(
                [[len(sample) - 1 for sample in group] for group in groups], expected
            )
            targets = torch.cat([sample[1:] for group in groups for sample in group])
            torch.testing.assert_close(targets, torch.cat([doc[1:] for doc in docs]))
