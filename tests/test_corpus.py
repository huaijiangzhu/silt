import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import lance
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from corpus import keep_probabilities, load_documents


class CorpusTest(unittest.TestCase):
    """Check source selection and document frequencies."""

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

    def test_mixture_probabilities(self) -> None:
        """Count repeated texts across sources before applying source weights."""
        rows = [("a", "x")] * 3 + [("b", "x"), ("a", "y"), ("b", "z")]
        self.assertEqual(keep_probabilities(rows, 0, {}).tolist(), [1] * 6)
        self.assertEqual(
            keep_probabilities(rows, 0.5, {"a": 0.5}).tolist(),
            [0.25, 0.25, 0.25, 0.5, 0.5, 1],
        )
