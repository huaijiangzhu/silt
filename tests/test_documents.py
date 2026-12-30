import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import lance
import pyarrow as pa

from silt.data.documents import select_document_rows


class DocumentRowsTest(unittest.TestCase):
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
            rows = select_document_rows(lance.dataset(str(path)), ["b", "a"])
            self.assertEqual(rows["row_index"].to_pylist(), [0, 1, 3, 4])
            self.assertEqual(rows["source_split"].null_count, 4)
            rows = select_document_rows(lance.dataset(str(path), version=1), ["all"])
            self.assertEqual(rows["row_index"].to_pylist(), [0, 1, 2, 3])
            for invalid in ([], ["a", "all"], ["a", "missing"]):
                with self.assertRaises(ValueError):
                    select_document_rows(lance.dataset(str(path)), source=invalid)

    def test_missing_source_split(self) -> None:
        """Never infer that unlabeled legacy partitions are safe for training."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.lance"
            lance.write_dataset(
                pa.table({"source": ["chat", "chat_test"], "text": ["a", "b"]}),
                str(path),
            )
            with self.assertRaisesRegex(ValueError, "source_split"):
                select_document_rows(lance.dataset(str(path)), source="all")

    def test_unknown_source_split(self) -> None:
        """A misspelled split label must not leak rows into training."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.lance"
            lance.write_dataset(
                pa.table({"source": ["x"], "text": ["foo"], "source_split": ["vald"]}),
                str(path),
            )
            with self.assertRaisesRegex(ValueError, "vald"):
                select_document_rows(lance.dataset(str(path)), source="x")
