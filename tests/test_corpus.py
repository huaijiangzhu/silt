import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import lance
import pyarrow as pa

from silt.data.documents import load_documents


class CorpusTest(unittest.TestCase):
    """Check source selection and snapshot pinning."""

    def test_source_selection(self) -> None:
        """Filter one snapshot without reordering rows or losing duplicates."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.lance"
            lance.write_dataset(
                pa.table(
                    {
                        "source": ["a", "b", "c", "a"],
                        "text": ["x", "y", "z", "x"],
                        "source_split": pa.nulls(4, pa.string()),
                    }
                ),
                str(path),
            )
            lance.write_dataset(
                pa.table(
                    {
                        "source": ["b"],
                        "text": ["w"],
                        "source_split": pa.nulls(1, pa.string()),
                    }
                ),
                str(path),
                mode="append",
            )
            rows, version = load_documents(path, source=["b", "a"])
            self.assertEqual(version, 2)
            self.assertEqual(rows["text"].to_pylist(), ["x", "y", "x", "w"])
            self.assertEqual(rows["source_split"].null_count, 4)
            rows, version = load_documents(path, source=["all"], version=1)
            self.assertEqual(version, 1)
            self.assertEqual(rows["text"].to_pylist(), ["x", "y", "z", "x"])
            for invalid in ([], ["a", "all"], ["a", "missing"]):
                with self.assertRaises(ValueError):
                    load_documents(path, source=invalid)

    def test_missing_source_split(self) -> None:
        """Never infer that unlabeled legacy partitions are safe for training."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.lance"
            lance.write_dataset(
                pa.table({"source": ["chat", "chat_test"], "text": ["a", "b"]}),
                str(path),
            )
            with self.assertRaisesRegex(ValueError, "source_split"):
                load_documents(path, source="all")

    def test_unknown_source_split(self) -> None:
        """A misspelled split label must not leak rows into training."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.lance"
            lance.write_dataset(
                pa.table({"source": ["x"], "text": ["foo"], "source_split": ["vald"]}),
                str(path),
            )
            with self.assertRaisesRegex(ValueError, "vald"):
                load_documents(path, source="x")
