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
                    {"source": ["a", "b", "c", "a"], "text": ["x", "y", "z", "x"]}
                ),
                str(path),
            )
            lance.write_dataset(
                pa.table({"source": ["b"], "text": ["w"]}), str(path), mode="append"
            )
            self.assertEqual(
                load_documents(path, source=["b", "a"]), (["x", "y", "x", "w"], 2)
            )
            self.assertEqual(
                load_documents(path, source=["all"], version=1),
                (["x", "y", "z", "x"], 1),
            )
            for invalid in ([], ["a", "all"], ["a", "missing"]):
                with self.assertRaises(ValueError):
                    load_documents(path, source=invalid)
