import itertools
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import lance
import pyarrow as pa
import torch

from silt.data import DocumentDataset, create_dataloader, split_into_samples
from silt.data.documents import load_documents, split_documents
from silt.data.sampler import sample_documents
from silt.tokenizers import SpecialToken, UnicodeBPE


class DocumentDatasetTest(unittest.TestCase):
    """Check document sampling and transitions across sample boundaries."""

    def test_whole_documents(self) -> None:
        """Preserve one cached token sequence per row even for repeated texts."""
        tokenizer = UnicodeBPE(list("abcd"), [])
        documents = DocumentDataset(["abcd", "a", "abcd"], tokenizer)
        self.assertEqual(len(documents), 3)
        self.assertIs(documents[0], documents[0])
        self.assertEqual(documents[0].tolist(), tokenizer.encode("abcd"))
        torch.testing.assert_close(documents[0], documents[2])
        samples = split_into_samples(documents, max_targets_per_sample=2)
        self.assertEqual([len(s) - 1 for s in samples], [2, 2, 1, 2, 2, 2, 1])
        with self.assertRaises(ValueError):
            split_into_samples(documents, max_targets_per_sample=0)

    def test_document_sampling(self) -> None:
        """Draw reproducible document indices without replacement each epoch."""
        documents = DocumentDataset(["abcd"] * 24, UnicodeBPE(list("abcd"), []))
        probabilities = torch.full((len(documents),), 0.5)

        def epochs() -> list[list[int]]:
            """Replay two draws with a dedicated generator."""
            rng = torch.Generator().manual_seed(42)
            return [
                list(sample_documents(documents, probabilities, rng).indices)
                for _ in range(2)
            ]

        first, second = epochs()
        self.assertEqual(epochs(), [first, second])
        self.assertNotEqual(first, second)
        for indices in (first, second):
            self.assertEqual(len(indices), len(set(indices)))
        tiny = torch.full_like(probabilities, 1e-20)
        subset = sample_documents(documents, tiny, torch.Generator().manual_seed(42))
        self.assertEqual(len(subset), 1)
        self.assertEqual(len(split_into_samples(subset, max_targets_per_sample=2)), 3)
        with self.assertRaises(ValueError):
            sample_documents(documents, probabilities[:-1], torch.Generator())

    def test_document_isolation(self) -> None:
        """Count every transition once without crossing document boundaries."""
        documents = ["abcde", "甲乙", "abcde", "z"]
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.lance"
            lance.write_dataset(
                pa.table(
                    {
                        "source": ["weibo"] * 4 + ["paper"],
                        "text": documents + ["ignored"],
                    }
                ),
                str(p),
            )
            loaded, version = load_documents(p, source="weibo")
        self.assertEqual(loaded, documents)
        self.assertEqual(version, 1)
        train, val = split_documents(
            loaded, validation_fraction=0.05, rng=torch.Generator().manual_seed(42)
        )
        self.assertFalse(set(train) & set(val))
        tokenizer = UnicodeBPE(list("abcdez甲乙"), [])
        expected = Counter(
            pair
            for document in documents
            for pair in itertools.pairwise(tokenizer.encode(document))
        )
        actual = Counter()
        for split in (train, val):
            starts = Counter()
            samples = split_into_samples(
                DocumentDataset(split, tokenizer), max_targets_per_sample=2
            )
            for batch in create_dataloader(samples, 3):
                self.assertLessEqual(
                    batch.packing.sample_offsets.diff().max().item(), 2
                )
                self.assertLessEqual(batch.target_ids.numel(), 3)
                for a, b in zip(batch.input_ids.tolist(), batch.target_ids.tolist()):
                    if a == SpecialToken.BOS:
                        starts[b] += 1
                    actual[a, b] += 1
            self.assertEqual(starts[tokenizer.encode("a")[1]], split.count("abcde"))
        self.assertEqual(expected, actual)
