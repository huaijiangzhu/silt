"""Check sampling within a source and mixing across sources independently."""

import unittest
from collections import Counter
from itertools import count, islice, repeat

import torch

from silt.data import (
    DocumentDataset,
    create_dataloader,
    mix_datasets,
    pack_sequences,
    sample_documents,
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
        documents = DocumentDataset(list("abcdefgh"), UnicodeBPE(list("abcdefgh"), []))

        def draws(seed: int) -> list[int]:
            """Read two complete source epochs."""
            stream = sample_documents(
                documents,
                probabilities=torch.ones(8),
                rng=torch.Generator().manual_seed(seed),
            )
            return [int(doc[1]) for doc in islice(stream, 16)]

        ids = draws(42)
        self.assertEqual(ids, draws(42))
        self.assertNotEqual(ids[:8], ids[8:])
        self.assertCountEqual(ids[:8], ids[8:])
        self.assertEqual(len(set(ids)), 8)
        tiny = sample_documents(
            documents, probabilities=torch.full((8,), 1e-20), rng=torch.Generator()
        )
        self.assertEqual(len(next(tiny)), 3)
        with self.assertRaises(ValueError):
            next(
                sample_documents(
                    documents, probabilities=torch.ones(7), rng=torch.Generator()
                )
            )

    def test_only_advance_selected_source(self) -> None:
        """Changing the mixture changes interleaving, preserving both streams."""
        draws = mix_datasets(
            {"a": count(), "b": count()},
            weights={"a": 3, "b": 7},
            rng=torch.Generator().manual_seed(12),
        )
        counts = Counter()
        for name, offset in islice(draws, 100):
            self.assertEqual(offset, counts[name])
            counts[name] += 1
        self.assertEqual(set(counts), {"a", "b"})

    def test_target_ratios(self) -> None:
        """Mix short and long sources by target count even across document cuts."""
        short = torch.tensor([1, 4, 2])
        long = torch.tensor([1] + [5] * 112 + [2])
        streams = {
            name: pack_sequences(
                repeat(document), sequence_length=16, max_targets_per_sample=15
            )
            for name, document in (("short", short), ("long", long))
        }
        mixture = mix_datasets(
            streams,
            weights={"short": 0.3, "long": 0.7},
            rng=torch.Generator().manual_seed(42),
        )
        counts = Counter()
        mixed = False
        for batch in islice(create_dataloader(mixture, tokens_per_batch=128), 512):
            self.assertEqual(batch.target_ids.numel(), 128)
            self.assertEqual(
                batch.tokens_by_source.get("short", 0),
                2 * (batch.target_ids == 4).sum().item(),
            )
            self.assertEqual(sum(batch.tokens_by_source.values()), 128)
            counts.update(batch.tokens_by_source)
            mixed |= len(batch.tokens_by_source) == 2
        self.assertTrue(mixed)
        self.assertAlmostEqual(counts["short"] / counts.total(), 0.3, delta=0.025)
