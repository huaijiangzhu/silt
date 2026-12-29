"""Verify positional reads, source mixing and document selection independently."""

import unittest
from itertools import islice

import numpy as np
import torch

from silt.data import ShuffledSampler, TokenBudgetSampler
from silt.data.sampler import downsample_duplicates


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
        ):
            with self.subTest(sampler=sampler):
                stream = iter(sampler)
                head = list(islice(stream, 23))
                # Read across a permutation boundary, out of order.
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
        """Unfiltered document draws jump directly to a distant offset."""
        start = 2**40 + 13
        sampler = ShuffledSampler(37, seed=42)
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


class TokenBudgetSamplerTest(unittest.TestCase):
    """Verify one independent multinomial draw per batch."""

    def test_random_access(self) -> None:
        """Drawing out of order, even at large offsets, reproduces NumPy's draw."""
        sampler = TokenBudgetSampler({"b": 7, "a": 3}, tokens_per_batch=2051, seed=43)
        other = TokenBudgetSampler({"a": 0.3, "b": 0.7}, tokens_per_batch=2051, seed=43)
        state = torch.get_rng_state()
        for index in (2**40 + 13, 0, 10, 1, 0, 2**40 + 13):
            expected = np.random.default_rng([43, index]).multinomial(2051, [0.3, 0.7])
            budget = sampler.sample(index)
            self.assertEqual(list(budget), ["a", "b"])
            self.assertEqual(list(budget.values()), expected.tolist())
            self.assertEqual(budget, other.sample(index))
            self.assertEqual(sum(budget.values()), 2051)
        torch.testing.assert_close(torch.get_rng_state(), state)
        changed = TokenBudgetSampler({"a": 3, "b": 7}, tokens_per_batch=2051, seed=20)
        self.assertNotEqual(sampler.sample(0), changed.sample(0))

    def test_small_budgets(self) -> None:
        """More sources than targets necessarily gives some sources zero tokens."""
        sampler = TokenBudgetSampler(
            {"a": 1, "b": 1, "c": 1}, tokens_per_batch=1, seed=3
        )
        self.assertEqual(sorted(sampler.sample(0).values()), [0, 0, 1])
        single = TokenBudgetSampler({"a": 8}, tokens_per_batch=17, seed=3)
        self.assertEqual(single.sample(97), {"a": 17})

    def test_invalid_budgets(self) -> None:
        """Reject invalid mixtures, batch sizes and positions."""
        for weights in (
            {},
            {"a": 0},
            {"b": -1},
            {"a": float("nan")},
            {"a": float("inf")},
        ):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                TokenBudgetSampler(weights, tokens_per_batch=128, seed=12)
        with self.assertRaises(ValueError):
            TokenBudgetSampler({"a": 1}, tokens_per_batch=0, seed=12)
        with self.assertRaises(ValueError):
            TokenBudgetSampler({"a": 1}, tokens_per_batch=128, seed=12).sample(-1)
