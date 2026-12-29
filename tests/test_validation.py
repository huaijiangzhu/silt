"""Exercise predefined splits without fitting a tokenizer on held-out text."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import lance
import pyarrow as pa
import torch

from silt.config import TrainingConfig
from silt.data.documents import load_document_splits
from silt.data.pipeline import load_training_data
from silt.tokenizers import fit_tokenizer
from tests import TINY_CONFIG_PATH


class ValidationSplitTest(unittest.TestCase):
    """Check source selection, exact copies and the training boundary."""

    def setUp(self) -> None:
        """Use different labels so the loader cannot rely on naming conventions."""
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "data.lance"
        preset = json.loads(TINY_CONFIG_PATH.read_bytes())
        preset["predefined_splits"] = {"chat": {"validation": "dev", "test": "final"}}
        self.config = TrainingConfig.model_validate(preset)
        self.write({"chat": ["a", "驗", "a", "測"], "dev": ["驗", "測", "測", "驗"]})

    def write(self, groups: dict[str, list[str]]) -> None:
        """Add one version of the fixture in row order."""
        rows = [
            {"source": name, "text": text}
            for name, texts in groups.items()
            for text in texts
        ]
        mode = "append" if self.path.exists() else "create"
        lance.write_dataset(pa.Table.from_pylist(rows), str(self.path), mode=mode)

    def test_predefined_split(self) -> None:
        """Remove every cross-split copy before fitting BPE, preserving other copies."""
        self.write({"final": ["測"]})
        self.write({"chat": ["later"], "dev": ["later still"]})
        for selection in ("chat", ["all"]):
            data = load_training_data(
                self.path, version=2, source=selection, config=self.config
            )
            self.assertEqual(data.version, 2)
            self.assertEqual(data.document_counts, {"train": 2, "val": 2})
            expected = fit_tokenizer(self.config.tokenizer, ["a", "a"])
            self.assertEqual(data.tokenizer.state_dict(), expected.state_dict())
            batch = next(data.training_batches)
            self.assertEqual(batch.tokens_by_source, {"chat": 128})
            self.assertEqual(batch.target_ids.tolist(), expected.encode("a")[1:] * 64)
            self.assertEqual(list(data.validation_loaders), ["chat"])
            for _ in range(2):
                loader = data.validation_loaders["chat"]
                targets = torch.cat([b.target_ids for b in loader])
                self.assertEqual(targets.tolist(), expected.encode("驗")[1:] * 2)

    def test_mixed_sources(self) -> None:
        """Give random sources their own holdout and respect it across all sources."""
        self.write({"final": ["測"], "chat": ["b"], "notes": ["b", "c", "驗", "測"]})
        splits = load_document_splits(
            self.path, source="all", version=None, config=self.config
        )
        self.assertEqual(splits.training, {"chat": ["a", "a"], "notes": ["c"]})
        self.assertEqual(
            splits.validation, {"chat": ["驗", "驗"], "notes": ["b", "驗"]}
        )

    def test_only_selected_sources_need_splits(self) -> None:
        """A snapshot without the configured test source can still train on notes."""
        self.write({"notes": ["a", "b"]})
        data = load_training_data(
            self.path, source="notes", version=None, config=self.config
        )
        self.assertEqual(data.document_counts, {"train": 1, "val": 1})
        with self.assertRaisesRegex(ValueError, "final"):
            load_document_splits(
                self.path, source="chat", version=1, config=self.config
            )

    def test_reserved_sources(self) -> None:
        """A validation or test label cannot be passed as a training source."""
        for source in ("dev", ["chat", "final"]):
            with (
                self.subTest(source=source),
                self.assertRaisesRegex(ValueError, "Held-out"),
            ):
                load_document_splits(
                    self.path, source=source, version=None, config=self.config
                )

    def test_empty_after_exclusions(self) -> None:
        """Fail before fitting if filtering empties either side of a split."""
        self.write({"final": ["測", "驗"]})
        with self.assertRaisesRegex(ValueError, "No validation"):
            load_document_splits(
                self.path, source="chat", version=2, config=self.config
            )
        self.write({"dev": ["a", "z"]})
        with self.assertRaisesRegex(ValueError, "No training"):
            load_document_splits(
                self.path, source="chat", version=3, config=self.config
            )
