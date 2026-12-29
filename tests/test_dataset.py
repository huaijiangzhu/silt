import itertools
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import call, patch

import lance
import pyarrow as pa
import torch

from silt.config import RandomSplitConfig
from silt.data import pack_documents, tokenize_documents
from silt.data.documents import load_documents
from silt.data.splits import split_documents
from silt.tokenizers import SpecialToken, UnicodeBPE
from tests import make_test_batch


class DocumentPackingTest(unittest.TestCase):
    """Check document sampling and transitions across sample boundaries."""

    def test_whole_documents(self) -> None:
        """Encode only requested rows and retain no tensor between draws."""
        tokenizer = UnicodeBPE(list("abcd"), [])
        with patch.object(tokenizer, "encode", wraps=tokenizer.encode) as encode:
            texts = ["abcd", "a", "abcd"]
            documents = tokenize_documents((texts[i] for i in [0, 0, 2]), tokenizer)
            encode.assert_not_called()
            first = next(documents)
            encode.assert_called_once_with("abcd")
            first[1] = SpecialToken.PAD
            second, third = documents
            torch.testing.assert_close(second, third)
            self.assertEqual(encode.call_args_list, [call("abcd")] * 3)
        self.assertEqual(second.tolist(), tokenizer.encode("abcd"))
        groups = pack_documents(
            tokenize_documents(texts, tokenizer),
            context_length=3,
            max_targets_per_sample=2,
            split_to_fit=False,
        )
        samples = itertools.chain.from_iterable(groups)
        self.assertEqual([len(s) - 1 for s in samples], [2, 2, 1, 2, 2, 2, 1])
        with self.assertRaises(ValueError):
            next(
                pack_documents(
                    [],
                    context_length=3,
                    max_targets_per_sample=0,
                    split_to_fit=False,
                )
            )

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
            loaded, version = load_documents(p, source="weibo")
        self.assertEqual(loaded["text"].to_pylist(), documents)
        self.assertEqual(version, 1)
        splits = split_documents(
            loaded, RandomSplitConfig(type="random", validation_fraction=0.05, seed=42)
        )
        train, val = splits.training["weibo"], splits.validation["weibo"]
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
            groups = pack_documents(
                tokenize_documents(split, tokenizer),
                max_targets_per_sample=2,
                context_length=3,
                split_to_fit=False,
            )
            for group in groups:
                batch = make_test_batch(group)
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
