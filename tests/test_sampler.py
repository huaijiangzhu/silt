"""Exercise deterministic document order and per-batch budgets."""

import unittest
from itertools import islice

import numpy as np
import torch

from silt.data import TokenBudgetSampler, shuffle_rows
from silt.data.sampler import derive_source_seed


class RowSamplingTest(unittest.TestCase):
    """Check random access and the distribution over original Lance positions."""

    def test_shuffle_all_rows(self) -> None:
        """Include each offset exactly once per permutation, even across fragments."""
        rows = np.arange(1, 131076, 2)
        stream = shuffle_rows(rows, seed=42)
        first = list(islice(stream, len(rows)))
        second = list(islice(stream, len(rows)))
        for draws in (first, second):
            np.testing.assert_array_equal(sorted(draws), rows)
        self.assertNotEqual(first, second)
        self.assertNotEqual(first, list(islice(shuffle_rows(rows, seed=17), len(rows))))
        np.testing.assert_array_equal(rows, np.arange(1, 131076, 2))

    def test_seek(self) -> None:
        """Resume mid-permutation, even at an offset too large for linear replay."""
        rows = np.arange(13) * 3 + 2
        reference = list(islice(shuffle_rows(rows, seed=42), 150))
        for start in (0, 1, 12, 13, 14, 42, 109):
            self.assertEqual(
                list(islice(shuffle_rows(rows, seed=42, start=start), 40)),
                reference[start : start + 40],
            )
        start = 2**40 + 3
        later = shuffle_rows(rows, seed=42, start=start)
        self.assertEqual(
            list(islice(later, 73))[23:],
            list(islice(shuffle_rows(rows, seed=42, start=start + 23), 50)),
        )

    def test_source_seeds(self) -> None:
        """Source order and unrelated sources cannot renumber a stream."""
        seeds = {name: derive_source_seed(42, name) for name in ("b", "a", "中文")}
        self.assertEqual(len(set(seeds.values())), 3)
        for name in sorted(seeds):
            self.assertEqual(seeds[name], derive_source_seed(42, name))
            self.assertNotEqual(seeds[name], derive_source_seed(17, name))

    def test_single_row(self) -> None:
        """Repeat the source's actual snapshot offset."""
        stream = shuffle_rows(np.array([71]), seed=42, start=2**40)
        self.assertEqual(list(islice(stream, 3)), [71] * 3)

    def test_invalid_draws(self) -> None:
        """Reject empty sources and invalid draw positions before sampling."""
        with self.assertRaises(ValueError):
            next(shuffle_rows(np.array([]), seed=42))
        with self.assertRaises(ValueError):
            next(shuffle_rows(np.arange(7), seed=42, start=-1))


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
