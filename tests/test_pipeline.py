"""Check the data pipeline on CPU without starting a training run."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lance
import pyarrow as pa
import torch

from silt.config import PredefinedSplitConfig, TrainingConfig
from silt.data.diffusion import prepare_denoising_batch
from silt.data.pipeline import load_training_data
from silt.tokenizers import UnicodeBPE, save_tokenizer
from tests import TINY_CONFIG_PATH


class TrainingDataTest(unittest.TestCase):
    """Exercise the split, vocabulary, training epochs and validation together."""

    def test_sampling_only_changes_training_batches(self) -> None:
        """Use a fixed external vocabulary even when its alphabet differs from training."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.token_mixture = {"second": 1e-30}
        # Seed 42 holds out "a" from the three distinct texts.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.lance"
            lance.write_dataset(
                pa.table(
                    {
                        "source": ["second", "first", "second", "first"],
                        "text": ["a", "b", "c", "a"],
                        "source_split": pa.nulls(4, pa.string()),
                    }
                ),
                str(path),
            )
            config.tokenizer = Path(tmp)
            tokenizer = UnicodeBPE(list("xcba"), [])
            save_tokenizer(tokenizer, config.tokenizer / "tokenizer.json")
            data = load_training_data(path, source="all", version=1, config=config)

        self.assertEqual(data.document_counts, {"train": 2, "val": 2})
        self.assertEqual(data.version, 1)
        self.assertEqual(data.tokenizer.state_dict(), tokenizer.state_dict())
        self.assertEqual(list(data.validation_loaders), ["second", "first"])
        for _ in range(2):
            training = next(data.training_batches)
            self.assertEqual(
                training.tokens_by_source, {"first": config.tokens_per_batch}
            )
            self.assertEqual(
                training.target_ids.tolist(),
                tokenizer.encode("b")[1:] * (config.tokens_per_batch // 2),
            )
            for loader in data.validation_loaders.values():
                targets = torch.cat([batch.target_ids for batch in loader])
                self.assertEqual(targets.tolist(), tokenizer.encode("a")[1:])

    def test_online_tokenization(self) -> None:
        """A long draw feeds successive batches without touching another source or validation."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.token_mixture = {"second": 1e-30}
        config.split = PredefinedSplitConfig(type="predefined")
        text = "a" * (2 * config.tokens_per_batch - 1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.lance"
            lance.write_dataset(
                pa.table(
                    {
                        "source": ["first", "second", "first"],
                        "text": [text, "b", "v"],
                        "source_split": ["train", "train", "validation"],
                    }
                ),
                str(path),
            )
            config.tokenizer = Path(tmp)
            save_tokenizer(UnicodeBPE(list("abv"), []), Path(tmp) / "tokenizer.json")
            with patch.object(
                UnicodeBPE, "encode", autospec=True, side_effect=UnicodeBPE.encode
            ) as encode:
                data = load_training_data(path, source="all", version=1, config=config)
                encode.assert_not_called()
                first = next(data.training_batches)
                second = next(data.training_batches)
                encode.assert_called_once_with(data.tokenizer, text)
                next(data.training_batches)
                self.assertEqual(encode.call_count, 2)
                next(iter(data.validation_loaders["first"]))
                self.assertEqual(encode.call_count, 3)
                encode.assert_called_with(data.tokenizer, "v")
            targets = torch.cat([first.target_ids, second.target_ids])
            self.assertEqual(targets.tolist(), data.tokenizer.encode(text)[1:])

    def test_missing_tokenizer(self) -> None:
        """Fail before reading the corpus when the requested artifact is absent."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        with TemporaryDirectory() as tmp:
            config.tokenizer = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError, "tokenizer.json"):
                load_training_data(
                    Path(tmp) / "missing.lance",
                    source="all",
                    version=None,
                    config=config,
                )

    def test_independent_streams_for_both_objectives(self) -> None:
        """Mixture draws stay stable across source epochs, reweighting duplicates and masking."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.lance"
            # The sources have different duplicate counts and pass lengths.
            lance.write_dataset(
                pa.table(
                    {
                        "source": ["a", "b"] + ["a"] * 12 + ["b"] * 2,
                        "text": ["a", "a"] + ["b"] * 11 + ["c", "d" * 121, "e" * 253],
                        "source_split": pa.nulls(16, pa.string()),
                    }
                ),
                str(path),
            )
            base = TrainingConfig.model_validate_json(
                TINY_CONFIG_PATH.read_bytes()
            ).model_dump()
            base.update(
                split={**base["split"], "validation_fraction": 0.2},
                token_mixture={"a": 3, "b": 7},
                tokens_per_batch=64,
            )
            base["model"]["context_length"] = 16
            base["tokenizer"] = Path(tmp)
            save_tokenizer(UnicodeBPE(list("abcde"), []), Path(tmp) / "tokenizer.json")
            draws = []
            for mixed in (False, True):
                if mixed:
                    base["model"].update(
                        type="mixed_block_diffusion",
                        tokens_per_block=4,
                        training_block_sizes=[1, 4, 8],
                    )
                    base["frequency_exponent"] = 1.0
                config = TrainingConfig.model_validate(base)
                data = load_training_data(path, source="all", version=1, config=config)
                rng = torch.Generator().manual_seed(config.seed + 3)
                history = []
                for _ in range(32):
                    batch = next(data.training_batches)
                    history.append(batch.tokens_by_source)
                    for count in batch.tokens_by_source.values():
                        self.assertEqual(count % config.model.context_length, 0)
                    self.assertEqual(batch.target_ids.numel(), 64)
                    self.assertTrue((batch.packing.position_ids[::16] == 0).all())
                    self.assertLessEqual(
                        batch.packing.sample_offsets.diff().max().item(),
                        config.model.max_targets_per_sample,
                    )
                    if mixed:
                        prepared = prepare_denoising_batch(
                            config.model,
                            batch,
                            data.tokenizer.vocab_size,
                            rng,
                            training=True,
                        )
                        self.assertLess(prepared.packing.position_ids.max().item(), 16)
                draws.append(history)
            self.assertTrue(any(len(batch) == 2 for batch in draws[0]))
            self.assertEqual(draws[0], draws[1])
