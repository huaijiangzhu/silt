import itertools
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import call, patch

import lance
import pyarrow as pa

from silt.config import RandomSplitConfig
from silt.data import SampleReader, build_next_token_batch
from silt.data.documents import read_texts
from silt.data.splits import load_document_splits
from silt.tokenizers import SpecialToken, UnicodeBPE
from tests import make_test_batch


class DocumentPackingTest(unittest.TestCase):
    """Check document sampling and transitions across sample boundaries."""

    def test_whole_documents(self) -> None:
        """Retain the final token when a long document spans multiple samples."""
        tokenizer = UnicodeBPE(list("abcd"), [])
        texts = ["abcd", "a", "abcd"]
        reader = SampleReader(map(tokenizer.encode, texts), max_targets_per_sample=2)
        samples = reader.read_samples(12, split_to_fit=True)
        self.assertEqual([len(s) - 1 for s in samples], [2, 2, 1, 2, 2, 2, 1])
        with self.assertRaises(ValueError):
            SampleReader([], max_targets_per_sample=0)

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
                        "source_split": pa.nulls(5, pa.string()),
                    }
                ),
                str(p),
            )
            snapshot = lance.dataset(str(p))
            splits = load_document_splits(
                snapshot,
                source="weibo",
                config=RandomSplitConfig(
                    type="random", validation_fraction=0.05, seed=42
                ),
            )
            train, val = [
                read_texts(snapshot, rows["weibo"].tolist()).to_pylist()
                for rows in (splits.training, splits.validation)
            ]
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
            reader = SampleReader(
                map(tokenizer.encode, split), max_targets_per_sample=2
            )
            while samples := reader.read_samples(3, split_to_fit=False):
                batch = make_test_batch(samples)
                self.assertLessEqual(batch.sample_offsets.diff().max().item(), 2)
                self.assertLessEqual(batch.target_ids.numel(), 3)
                for a, b in zip(batch.input_ids.tolist(), batch.target_ids.tolist()):
                    if a == SpecialToken.BOS:
                        starts[b] += 1
                    actual[a, b] += 1
            self.assertEqual(starts[tokenizer.encode("a")[1]], split.count("abcde"))
        self.assertEqual(expected, actual)

    def test_build_next_token_batch(self) -> None:
        """Pair tokens within each sample and count all targets from each source."""
        samples = [
            [SpecialToken.BOS, 4, 5, SpecialToken.EOS],
            [SpecialToken.BOS, 6, SpecialToken.EOS],
        ]
        batch = build_next_token_batch({"a": samples[:1], "b": samples[1:]})
        self.assertEqual(batch.tokens_by_source, {"a": 3, "b": 2})
        self.assertEqual(batch.input_ids.tolist(), [1, 4, 5, 1, 6])
        self.assertEqual(batch.target_ids.tolist(), [4, 5, 2, 6, 2])
        self.assertEqual(batch.positions_in_sample.tolist(), [0, 1, 2, 0, 1])
        self.assertEqual(batch.sample_offsets.tolist(), [0, 3, 5])

    def test_exhausted_source(self) -> None:
        """An exact read must fail even if there are some targets left."""
        reader = SampleReader([[1, 4, 2]], max_targets_per_sample=2)
        with self.assertRaisesRegex(ValueError, "exhausted"):
            reader.read_samples(3, split_to_fit=True)

    def test_read_whole_samples_on_demand(self) -> None:
        """An exact batch boundary must not request the next validation row."""
        tokenizer = UnicodeBPE(list("abcdef"), [])
        with patch.object(tokenizer, "encode", wraps=tokenizer.encode) as encode:
            reader = SampleReader(
                map(tokenizer.encode, ["abc", "d", "ef"]),
                max_targets_per_sample=2,
            )
            encode.assert_not_called()
            first = reader.read_samples(4, split_to_fit=False)
            self.assertEqual([len(s) - 1 for s in first], [2, 2])
            encode.assert_called_once_with("abc")
            tail = []
            while samples := reader.read_samples(4, split_to_fit=False):
                tail.append(make_test_batch(samples).num_targets)
            self.assertEqual(tail, [4, 1])
            self.assertEqual(
                encode.call_args_list, [call("abc"), call("d"), call("ef")]
            )

    def test_pack_across_documents_and_context_boundaries(self) -> None:
        """The last target of a cut becomes the next segment's first input."""
        docs = [[1, 4, 2], [1, 5, 6, 7, 8, 9, 2]]
        reader = SampleReader(docs, max_targets_per_sample=3)
        batch = build_next_token_batch({"a": reader.read_samples(8, split_to_fit=True)})
        self.assertEqual(batch.input_ids.tolist(), [1, 4, 1, 5, 6, 7, 8, 9])
        self.assertEqual(batch.target_ids.tolist(), [4, 2, 5, 6, 7, 8, 9, 2])
        self.assertEqual(batch.positions_in_sample.tolist(), [0, 1, 0, 1, 2, 0, 1, 2])
        self.assertEqual(batch.sample_offsets.tolist(), [0, 2, 5, 8])
        self.assertEqual(batch.tokens_by_source, {"a": 8})
        self.assertNotIn(SpecialToken.BOS, batch.target_ids)
        self.assertEqual(batch.target_ids.tolist().count(SpecialToken.EOS), 2)

    def test_split_to_fit(self) -> None:
        """Only split at a requested budget boundary when allowed. Keep every target."""
        docs = [list(range(181)), list(range(101))]
        for split, expected in [(True, [[180, 76], [24]]), (False, [[180], [100]])]:
            reader = SampleReader(docs, max_targets_per_sample=256)
            first = reader.read_samples(256, split_to_fit=split)
            second = reader.read_samples(24 if split else 256, split_to_fit=split)
            self.assertEqual(
                [[len(s) - 1 for s in samples] for samples in (first, second)], expected
            )
            targets = [token for sample in first + second for token in sample[1:]]
            self.assertEqual(targets, [token for doc in docs for token in doc[1:]])
