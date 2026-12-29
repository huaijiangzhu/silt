"""Check sampling within a source and mixing across sources independently."""

import unittest
from collections import Counter
from itertools import islice
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from silt.data import (
    DocumentDataset,
    MixtureDataset,
    PackedDataset,
    ShuffledDocumentSampler,
    build_next_token_batch,
)
from silt.data.sampler import keep_probabilities
from silt.tokenizers import UnicodeBPE


class SamplingTest(unittest.TestCase):
    """Check document frequencies, source weights and independent RNGs."""

    def test_duplicate_frequency(self) -> None:
        """Bernoulli probabilities depend only on duplicate counts in this source."""
        texts = ["abc"] * 4 + ["d"]
        self.assertEqual(keep_probabilities(texts, 0).tolist(), [1] * 5)
        self.assertEqual(keep_probabilities(texts, 0.5).tolist(), [0.5] * 4 + [1])
        self.assertEqual(keep_probabilities(["abc"], 0.5).tolist(), [1])

    def test_document_epochs(self) -> None:
        """Shuffle retained documents once per pass without losing long tails."""
        sampler = ShuffledDocumentSampler(
            list("abcdefgh"), frequency_exponent=0, seed=42
        )
        ids = list(islice(sampler, 16))
        self.assertEqual(ids, list(islice(sampler, 16)))
        self.assertNotEqual(ids[:8], ids[8:])
        self.assertCountEqual(ids[:8], range(8))
        self.assertCountEqual(ids[8:], range(8))
        with self.assertRaises(ValueError):
            ShuffledDocumentSampler([], frequency_exponent=0, seed=42)

    def test_empty_pass(self) -> None:
        """Draw one document even if downsampling rejected every copy."""
        sampler = ShuffledDocumentSampler(["x", "x"], frequency_exponent=1, seed=42)
        with patch("torch.bernoulli", return_value=torch.zeros(2)):
            self.assertIn(next(iter(sampler)), [0, 1])

    def test_only_advance_selected_source(self) -> None:
        """Preserve order within each source and replay the same finite mixture."""
        documents = [torch.tensor([1, index]) for index in range(100)]
        sources = [
            PackedDataset(
                name,
                documents,
                context_length=1,
                max_targets_per_sample=1,
                split_to_fit=True,
            )
            for name in ("b", "a")
        ]
        dataset = MixtureDataset(
            sources, weights={"a": 3, "b": 7}, seed=12, num_groups=100
        )
        counts = Counter()
        order = []
        for name, samples in dataset:
            self.assertEqual(samples[0][-1].item(), counts[name])
            counts[name] += 1
            order.append(name)
        self.assertEqual(set(counts), {"a", "b"})
        self.assertEqual(len(order), 100)
        self.assertEqual(order, [name for name, _ in dataset])

    def test_exhausted_source(self) -> None:
        """Report the exhausted source if it cannot supply the requested groups."""
        source = PackedDataset(
            "a",
            [torch.tensor([1, 2])],
            context_length=1,
            max_targets_per_sample=1,
            split_to_fit=True,
        )
        with self.assertRaisesRegex(ValueError, "Source 'a' was exhausted"):
            list(MixtureDataset([source], weights={}, seed=12, num_groups=2))

    def test_target_ratios(self) -> None:
        """Mix short and long sources by target count even across document cuts."""
        tokenizer = UnicodeBPE(["x", "y"], [])
        short_id = tokenizer.encode("x")[1]
        sources = [
            PackedDataset(
                name,
                DocumentDataset(texts, tokenizer),
                sampler=ShuffledDocumentSampler(texts, frequency_exponent=0, seed=seed),
                context_length=16,
                max_targets_per_sample=15,
                split_to_fit=True,
            )
            for name, texts, seed in [("short", ["x"], 47), ("long", ["y" * 112], 46)]
        ]
        dataset = MixtureDataset(
            sources,
            weights={"short": 0.3, "long": 0.7},
            seed=43,
            num_groups=512 * 8,
        )
        loader = DataLoader(dataset, batch_size=8, collate_fn=build_next_token_batch)
        counts = Counter()
        mixed = False
        for batch in loader:
            self.assertEqual(batch.target_ids.numel(), 128)
            self.assertEqual(
                batch.tokens_by_source.get("short", 0),
                2 * (batch.target_ids == short_id).sum().item(),
            )
            self.assertEqual(sum(batch.tokens_by_source.values()), 128)
            counts.update(batch.tokens_by_source)
            mixed |= len(batch.tokens_by_source) == 2
        self.assertTrue(mixed)
        self.assertAlmostEqual(counts["short"] / counts.total(), 0.3, delta=0.025)
