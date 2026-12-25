import itertools
import sys
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import lance
import pyarrow as pa
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from corpus import load_documents, split_documents
from dataloader import create_dataloader
from dataset import DocumentDataset
from tokenizer import CharacterTokenizer, SpecialToken


class DocumentDatasetTest(unittest.TestCase):
    """Check document sampling and transitions across sample boundaries."""

    def test_document_sampling(self) -> None:
        """Resample every epoch without dropping parts of long documents."""
        docs = ["abcd"] * 24
        dataset = DocumentDataset(docs, CharacterTokenizer.from_documents(docs), 2)
        probabilities = torch.full((len(docs),), 0.5)

        def epochs() -> list[list[int]]:
            """Replay two draws with a dedicated generator."""
            rng = torch.Generator().manual_seed(42)
            return [
                list(dataset.sample_documents(probabilities, rng).indices)
                for _ in range(2)
            ]

        first, second = epochs()
        self.assertEqual(epochs(), [first, second])
        self.assertNotEqual(first, second)
        for indices in (first, second):
            self.assertEqual(len(indices), len(set(indices)))
            counts = Counter(i // 3 for i in indices)
            self.assertEqual(set(counts.values()), {3})
        tiny = torch.full_like(probabilities, 1e-20)
        subset = dataset.sample_documents(tiny, torch.Generator().manual_seed(42))
        self.assertEqual(len(subset), 3)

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
        tokenizer = CharacterTokenizer.from_documents(loaded)
        ids = {c: i for i, c in enumerate(tokenizer.chars, len(SpecialToken))}
        expected = Counter()
        for document in documents:
            seq = [SpecialToken.BOS, *map(ids.get, document), SpecialToken.EOS]
            expected.update(itertools.pairwise(seq))
        actual = Counter()
        for split in (train, val):
            starts = Counter()
            dataset = DocumentDataset(split, tokenizer, context_length=2)
            for x, y in create_dataloader(dataset, 3):
                self.assertLessEqual(x.size(1), 2)
                for a, b in zip(x.tolist(), y.tolist()):
                    if a[0] == SpecialToken.BOS:
                        starts[b[0]] += 1
                    actual.update((u, v) for u, v in zip(a, b) if v != SpecialToken.PAD)
            self.assertIn(starts[ids["a"]], (0, 2))
        self.assertEqual(expected, actual)
