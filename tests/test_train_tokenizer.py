"""Check standalone BPE training against real Lance snapshots."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lance
import pyarrow as pa

from silt.config import TokenizerTrainingConfig
from silt.tokenizers import fit_tokenizer, load_tokenizer
from silt.train_tokenizer import main, train_tokenizer
from tests import TOKENIZER_CONFIG_PATH


class TrainTokenizerTest(unittest.TestCase):
    """Keep the vocabulary independent of model training and protected holdouts."""

    def test_selected_snapshot_and_splits(self) -> None:
        """Keep duplicates, exclude held-out copies and record the pinned input."""
        rows = pa.table(
            {
                "source": ["chat"] * 6 + ["other"],
                "source_split": ["train"] * 4 + ["validation", "test", "train"],
                "text": ["你好", "你好", "甲", "乙", "甲", "乙", "丙"],
            }
        )
        with TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "data.lance", Path(tmp) / "vocab"
            lance.write_dataset(rows, str(data))
            lance.write_dataset(rows, str(data), mode="append")
            argv = [
                "silt-train-tokenizer",
                "--data",
                str(data),
                "--version",
                "1",
                "--source",
                "chat",
                "--config",
                str(TOKENIZER_CONFIG_PATH),
                "--out",
                str(out),
            ]
            with patch("sys.argv", argv), patch("os.umask"):
                main()
            config = TokenizerTrainingConfig.model_validate_json(
                TOKENIZER_CONFIG_PATH.read_bytes()
            )
            self.assertEqual(
                json.loads((out / "config.json").read_bytes()),
                config.model_dump(mode="json"),
            )
            tokenizer = load_tokenizer(out / "tokenizer.json")
            expected = fit_tokenizer(config.tokenizer, ["你好", "你好"])
            self.assertEqual(tokenizer.state_dict(), expected.state_dict())
            metadata = json.loads((out / "metadata.json").read_bytes())
            self.assertEqual(metadata["version"], 1)
            self.assertEqual(metadata["source"], ["chat"])
            self.assertEqual(metadata["training_documents"], {"chat": 2})
            self.assertEqual(metadata["vocab_size"], tokenizer.vocab_size)
            with self.assertRaises(FileExistsError):
                train_tokenizer(
                    data, source=["chat"], version=None, config=config, out=out
                )
            self.assertEqual(
                load_tokenizer(out / "tokenizer.json").state_dict(),
                expected.state_dict(),
            )

    def test_unassigned_rows(self) -> None:
        """Fit randomized splits with the same seed and distinct-text rules as training."""
        with TemporaryDirectory() as tmp:
            data, out = Path(tmp) / "data.lance", Path(tmp) / "vocab"
            lance.write_dataset(
                pa.table(
                    {
                        "source": ["a", "a", "b", "b"],
                        "source_split": pa.nulls(4, pa.string()),
                        "text": ["a", "b", "a", "c"],
                    }
                ),
                str(data),
            )
            config = TokenizerTrainingConfig.model_validate_json(
                TOKENIZER_CONFIG_PATH.read_bytes()
            )
            train_tokenizer(data, source=["all"], version=None, config=config, out=out)
            tokenizer = load_tokenizer(out / "tokenizer.json")
            self.assertEqual(tokenizer.alphabet, ["b", "c"])
