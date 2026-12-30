"""Exercise split policies across sources and through the training pipeline."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import lance
import pyarrow as pa
import torch

from silt.config import (
    PredefinedSplitConfig,
    RandomSplitConfig,
    SplitConfig,
    TrainingConfig,
)
from silt.data.dataloader import load_training_data
from silt.data.splits import DocumentSplits, load_document_splits
from silt.tokenizers import UnicodeBPE, save_tokenizer
from tests import TINY_CONFIG_PATH


class ValidationSplitTest(unittest.TestCase):
    """Cross-split copies must never reach BPE or training."""

    def setUp(self) -> None:
        """Include duplicates within and across every published partition."""
        self.rows = pa.table(
            {
                "source": ["chat"] * 9,
                "source_split": ["train"] * 4 + ["validation"] * 4 + ["test"],
                "text": ["a", "v", "a", "t", "v", "t", "t", "v", "t"],
            }
        )
        self.predefined = PredefinedSplitConfig(type="predefined")
        self.random = RandomSplitConfig(
            type="random", seed=42, validation_fraction=0.05
        )

    def split_documents(self, rows: pa.Table, policy: SplitConfig) -> DocumentSplits:
        """Resolve real snapshot offsets for this fixture."""
        with TemporaryDirectory() as tmp:
            snapshot = lance.write_dataset(rows, str(Path(tmp) / "test.lance"))
            return load_document_splits(snapshot, source="all", config=policy)

    def test_predefined_split(self) -> None:
        """Retain duplicate rows within a split and isolate test and validation."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.lance"
            lance.write_dataset(self.rows, str(path))
            lance.write_dataset(self.rows, str(path), mode="append")
            preset = json.loads(TINY_CONFIG_PATH.read_bytes())
            expected = UnicodeBPE(["a"], [])
            save_tokenizer(expected, Path(tmp) / "tokenizer.json")
            preset["tokenizer"] = tmp
            preset["prefetch_depth"] = 0
            for selection in ("chat", ["all"]):
                config = TrainingConfig.model_validate(
                    {**preset, "split": self.predefined}
                )
                data = load_training_data(
                    path, version=1, source=selection, config=config
                )
                self.assertEqual(data.version, 1)
                self.assertEqual(data.document_counts, {"train": 2, "val": 2})
                self.assertEqual(data.tokenizer.state_dict(), expected.state_dict())
                batch = next(iter(data))
                self.assertEqual(batch.tokens_by_source, {"chat": 128})
                self.assertEqual(
                    batch.target_ids.tolist(), expected.encode("a")[1:] * 64
                )
                for _ in range(2):
                    targets = torch.cat(
                        [
                            b.target_ids
                            for source, b in data.validation_batches()
                            if source == "chat"
                        ]
                    )
                    self.assertEqual(targets.tolist(), expected.encode("v")[1:] * 2)

    def test_predefined_with_unassigned_sources(self) -> None:
        """Apply the fallback only to unlabeled texts and protect matches globally."""
        notes = pa.table(
            {
                "source": ["notes"] * 5,
                "source_split": pa.array([None] * 5, type=pa.string()),
                "text": ["b", "c", "b", "v", "t"],
            }
        )
        rows = pa.concat_tables([self.rows, notes])
        with self.assertRaisesRegex(ValueError, "source_split"):
            self.split_documents(rows, self.predefined)
        policy = PredefinedSplitConfig(type="predefined", unassigned=self.random)
        split = self.split_documents(rows, policy)
        self.assertEqual(
            {k: v.tolist() for k, v in split.training.items()},
            {"chat": [0, 2], "notes": [10]},
        )
        self.assertEqual(
            {k: v.tolist() for k, v in split.validation.items()},
            {"chat": [4, 7], "notes": [9, 11]},
        )

    def test_one_unassigned_document(self) -> None:
        """A singleton can train when another source provides validation."""
        note = pa.table(
            {
                "source": ["notes"],
                "source_split": pa.array([None], type=pa.string()),
                "text": ["b"],
            }
        )
        policy = PredefinedSplitConfig(type="predefined", unassigned=self.random)
        split = self.split_documents(pa.concat_tables([self.rows, note]), policy)
        self.assertEqual(split.training["notes"].tolist(), [9])
        self.assertEqual(split.validation["chat"].tolist(), [4, 7])

    def test_random_resplit(self) -> None:
        """A new holdout can only draw from eligible texts, never published holdouts."""
        extra = pa.table(
            {
                "source": ["chat"] * 10,
                "source_split": ["train"] * 10,
                "text": list("0123456789"),
            }
        )
        rows = pa.concat_tables([extra, self.rows])
        first = self.split_documents(rows, self.random)
        self.assertEqual(
            first.validation["chat"].tolist(),
            self.split_documents(rows, self.random).validation["chat"].tolist(),
        )
        other = self.split_documents(rows, self.random.model_copy(update={"seed": 123}))
        self.assertNotEqual(
            first.validation["chat"].tolist(), other.validation["chat"].tolist()
        )
        for result in [first, other]:
            train, val = [
                rows["text"].take(part["chat"]).to_pylist()
                for part in (result.training, result.validation)
            ]
            self.assertCountEqual(train + val, [*list("0123456789"), "a", "a"])
            self.assertTrue(set(train).isdisjoint(val))

    def test_invalid_text(self) -> None:
        """Reject empty or missing content before selecting a random holdout."""
        for invalid in (None, "", "  "):
            rows = self.rows.set_column(
                2, "text", pa.array([invalid] + list("abcdefgh"))
            )
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "nonempty text"),
            ):
                self.split_documents(rows, self.random)

    def test_empty_after_exclusions(self) -> None:
        """Fail before fitting if filtering empties either side of a split."""
        for indices in ([0, 1], [1, 4], [0, 5, 8]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                self.split_documents(self.rows.take(indices), self.predefined)
