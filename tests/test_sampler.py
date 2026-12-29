"""Verify positional reads, source mixing and document selection independently."""

import unittest
from collections import Counter
from functools import partial
from itertools import islice

import numpy as np
import torch
from torch.utils.data import DataLoader

from silt.data import (
    PackedDataset,
    ShuffledSampler,
    WeightedSampler,
    build_next_token_batch,
)
from silt.data.dataset import mix_sources
from silt.data.sampler import derive_source_seed, downsample_duplicates
from silt.tokenizers import UnicodeBPE


class SamplingTest(unittest.TestCase):
    """Check draw positions independently of requests and iterator lifetimes."""

    def test_random_access(self) -> None:
        """A draw has the same value in a slice, a partition and the live iterator."""
        texts = ["a"] * 8 + ["b"] * 3 + ["c"]
        selection = downsample_duplicates(texts, 0.5)
        state = torch.get_rng_state()
        for sampler in (
            ShuffledSampler(13, seed=42),
            ShuffledSampler(len(texts), seed=42, select_indices=selection),
            WeightedSampler([1, 2, 3, 4], seed=42),
        ):
            with self.subTest(sampler=sampler):
                stream = iter(sampler)
                head = list(islice(stream, 23))
                # Read across a permutation or buffer boundary, out of order.
                tail = sampler.sample(start=1019, count=107)
                prefix = sampler.sample(start=0, count=1019)
                complete = sampler.sample(start=0, count=1126)
                torch.testing.assert_close(torch.cat([prefix, tail]), complete)
                self.assertEqual(complete.tolist(), head + list(islice(stream, 1103)))
                self.assertEqual(sampler.sample(1033, 1).item(), tail[14].item())
                self.assertEqual(sampler.sample(17, 0).shape, (0,))
                self.assertEqual(complete.dtype, torch.long)
                self.assertEqual(list(islice(sampler, 23)), head)
                with self.assertRaises(ValueError):
                    sampler.sample(-1, 4)
                with self.assertRaises(ValueError):
                    sampler.sample(2, -1)
        torch.testing.assert_close(torch.get_rng_state(), state)

    def test_large_positions(self) -> None:
        """Unfiltered and categorical reads jump directly to a distant offset."""
        start = 2**40 + 13
        for sampler in (ShuffledSampler(37, seed=42), WeightedSampler([2, 3], seed=15)):
            actual = sampler.sample(start, 103)
            torch.testing.assert_close(actual[11:], sampler.sample(start + 11, 92))

    def test_selection_plugin(self) -> None:
        """A selector can supply a fixed array without exposing it to in-place shuffles."""
        even_rows = np.arange(0, 18, 2)
        sampler = ShuffledSampler(18, seed=13, select_indices=lambda rng: even_rows)
        before = sampler.sample(3, 20)
        self.assertEqual(before.remainder(2).sum().item(), 0)
        torch.testing.assert_close(before, sampler.sample(3, 20))
        np.testing.assert_array_equal(even_rows, np.arange(0, 18, 2))

    def test_unique_rows_need_no_filter(self) -> None:
        """Keep direct jumps even when the policy is enabled for a small unique source."""
        self.assertIsNone(downsample_duplicates(["a", "b", "c"], 0.5))
        self.assertEqual(
            ShuffledSampler(1, seed=1).sample(2**40, 3).tolist(), [0, 0, 0]
        )

    def test_coverage(self) -> None:
        """A complete permutation visits each row exactly once."""
        sampler = ShuffledSampler(65537, seed=42)
        first, second = sampler.sample(0, 2 * sampler.size).chunk(2)
        for draws in (first, second):
            torch.testing.assert_close(draws.sort().values, torch.arange(sampler.size))
        self.assertFalse(torch.equal(first, second))
        self.assertFalse(
            torch.equal(
                first, ShuffledSampler(sampler.size, seed=17).sample(0, sampler.size)
            )
        )
        with self.assertRaises(ValueError):
            ShuffledSampler(0, seed=42)

    def test_duplicate_frequency(self) -> None:
        """16 copies contribute four expected draws beside 16 unique rows."""
        texts = ["x"] * 16 + list("abcdefghijklmnop")
        select = downsample_duplicates(texts, 0.5)
        np.testing.assert_array_equal(select.probabilities, [0.25] * 16 + [1.0] * 16)
        draws = ShuffledSampler(len(texts), seed=42, select_indices=select).sample(
            0, 20000
        )
        self.assertAlmostEqual((draws < 16).double().mean().item(), 0.2, delta=0.01)

    def test_empty_selection_fallback(self) -> None:
        """A source made entirely of copies can survive an all-rejected draw."""
        select = downsample_duplicates(["x", "x"], 1.0)
        # Confirm the fixture really rejects both rows before the fallback.
        self.assertTrue((np.random.default_rng(4).random(2) >= 0.5).all())
        selected = select(np.random.default_rng(4))
        self.assertEqual(len(selected), 1)
        self.assertIn(selected[0], (0, 1))

    def test_invalid_source_weights(self) -> None:
        """Reject distributions that cannot produce a valid stream."""
        for weights in ([], [0], [-1, 1], [float("nan")], [float("inf")]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                WeightedSampler(weights, seed=12)

    def test_only_advance_selected_source(self) -> None:
        """Unselected sources retain their unread samples across draws."""
        streams = {
            name: iter([[torch.tensor([1, i])] for i in range(100)])
            for name in ("b", "a")
        }
        counts = Counter()
        order = mix_sources(
            streams, token_mixture={"a": 3, "b": 7}, seed=12, num_groups=100
        )
        for position, group in enumerate(order):
            self.assertEqual(group.index, position)
            self.assertEqual(group.samples[0][-1].item(), counts[group.source])
            counts[group.source] += 1
        self.assertEqual(set(counts), {"a", "b"})
        self.assertEqual(counts.total(), 100)

    def test_exhausted_source(self) -> None:
        """Report the exhausted source if it cannot supply the requested groups."""
        streams = {"a": iter([[torch.tensor([1, 2])]])}
        with self.assertRaisesRegex(ValueError, "Source 'a' was exhausted"):
            list(mix_sources(streams, token_mixture={}, seed=12, num_groups=2))

    def test_target_ratios(self) -> None:
        """Mix short and long sources by target count even across document cuts."""
        tokenizer = UnicodeBPE(["x", "y"], [])
        short_id = tokenizer.encode("x")[1]
        dataset = PackedDataset(
            sources={
                name: (
                    texts,
                    ShuffledSampler(len(texts), seed=derive_source_seed(46, name)),
                )
                for name, texts in {"short": ["x"], "long": ["y" * 112]}.items()
            },
            tokenizer=tokenizer,
            context_length=16,
            max_targets_per_sample=15,
            split_to_fit=True,
            combine_sources=partial(
                mix_sources,
                token_mixture={"short": 0.3, "long": 0.7},
                seed=43,
                num_groups=512 * 8,
            ),
        )
        loader = DataLoader(dataset, batch_size=8, collate_fn=build_next_token_batch)
        counts = Counter()
        mixed = False
        for batch in loader:
            self.assertEqual(batch.num_targets, 128)
            self.assertEqual(
                batch.tokens_by_source.get("short", 0),
                2 * (batch.target_ids == short_id).sum().item(),
            )
            self.assertEqual(sum(batch.tokens_by_source.values()), 128)
            counts.update(batch.tokens_by_source)
            mixed |= len(batch.tokens_by_source) == 2
        self.assertTrue(mixed)
        self.assertAlmostEqual(counts["short"] / counts.total(), 0.3, delta=0.025)
