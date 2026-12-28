"""Check the data pipeline on CPU without starting a training run."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import lance
import pyarrow as pa
import torch

from silt.config import TrainingConfig
from silt.data.pipeline import load_training_data
from silt.tokenizers import fit_tokenizer
from tests import TINY_CONFIG_PATH


class TrainingDataTest(unittest.TestCase):
    """Exercise the split, vocabulary, training epochs and validation together."""

    def test_sampling_only_changes_training_batches(self) -> None:
        """Fit BPE before sampling and keep duplicates together across sources."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.source_weights = {"second": 1e-30}
        # Seed 42 holds out "a" from the three distinct texts.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.lance"
            lance.write_dataset(
                pa.table(
                    {
                        "source": ["second", "first", "second", "first"],
                        "text": ["a", "b", "c", "a"],
                    }
                ),
                str(path),
            )
            data = load_training_data(path, source="all", version=1, config=config)

        self.assertEqual(data.document_counts, {"train": 2, "val": 2})
        self.assertEqual(data.version, 1)
        tokenizer = fit_tokenizer(config.tokenizer, ["b", "c"])
        self.assertEqual(data.tokenizer.state_dict(), tokenizer.state_dict())
        self.assertEqual(list(data.validation_loaders), ["second", "first"])
        for _ in range(2):
            training = next(data.training_batches)
            self.assertEqual(training.target_ids.tolist(), tokenizer.encode("b")[1:])
            for loader in data.validation_loaders.values():
                targets = torch.cat([batch.target_ids for batch in loader])
                self.assertEqual(targets.tolist(), tokenizer.encode("a")[1:])
