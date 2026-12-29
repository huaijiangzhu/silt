"""Check the data pipeline on CPU without starting a training run."""

import unittest
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import current_thread
from unittest.mock import patch

import lance
import pyarrow as pa
import torch

from silt.config import PredefinedSplitConfig, TrainingConfig
from silt.data.diffusion import DenoisingBatch, prepare_denoising_batch
from silt.data.pipeline import load_training_data
from silt.data.prefetch import prefetch_batches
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
                history = []
                for _ in range(32):
                    batch = next(data.training_batches)
                    history.append(batch.tokens_by_source)
                    for count in batch.tokens_by_source.values():
                        self.assertEqual(count % config.model.context_length, 0)
                    self.assertEqual(batch.num_targets, 64)
                    self.assertLess(batch.packing.position_ids.max().item(), 16)
                    if mixed:
                        self.assertIsInstance(batch, DenoisingBatch)
                        self.assertEqual(
                            batch.prediction_slots.shape, batch.target_ids.shape
                        )
                        self.assertEqual(
                            batch.loss_weights.shape, batch.target_ids.shape
                        )
                    else:
                        self.assertTrue((batch.packing.position_ids[::16] == 0).all())
                        self.assertLessEqual(
                            batch.packing.sample_offsets.diff().max().item(),
                            config.model.max_targets_per_sample,
                        )
                draws.append(history)
            self.assertTrue(any(len(batch) == 2 for batch in draws[0]))
            self.assertEqual(draws[0], draws[1])

    def test_prefetched_denoising_batches(self) -> None:
        """The producer draws training noise in order and replays validation noise."""
        settings = TrainingConfig.model_validate_json(
            TINY_CONFIG_PATH.read_bytes()
        ).model_dump()
        settings["model"].update(
            type="mixed_block_diffusion",
            tokens_per_block=4,
            training_block_sizes=[1, 4, 8],
        )
        settings["split"] = {"type": "predefined"}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.lance"
            lance.write_dataset(
                pa.table(
                    {
                        "source": ["a", "a", "b", "b"],
                        "text": ["ab" * 10, "aa" * 12, "ba" * 10, "bb" * 12],
                        "source_split": ["train", "validation"] * 2,
                    }
                ),
                str(path),
            )
            settings["tokenizer"] = Path(tmp)
            save_tokenizer(UnicodeBPE(list("ab"), []), Path(tmp) / "tokenizer.json")
            config = TrainingConfig.model_validate(settings)
            data = load_training_data(path, source="all", version=1, config=config)
            reference = load_training_data(path, source="all", version=1, config=config)

        def prepare(*args, **kwargs) -> DenoisingBatch:
            self.assertIsNot(current_thread(), consumer)
            return prepare_denoising_batch(*args, **kwargs)

        consumer = current_thread()
        with (
            patch(
                "silt.data.pipeline.prepare_denoising_batch", side_effect=prepare
            ) as draw,
            prefetch_batches(islice(data.training_batches, 4), depth=2) as batches,
        ):
            actual = list(batches)
            self.assertEqual(draw.call_count, 4)
        for batch in actual:
            self.assertEqual(batch.num_targets, config.tokens_per_batch)
            self.assertEqual(sum(batch.tokens_by_source.values()), batch.num_targets)
            self.assert_batches_equal(batch, next(reference.training_batches))

        for depth in (0, 2):
            rng = torch.Generator().manual_seed(0)
            for source, stream in data.validation_batches():
                with prefetch_batches(stream, depth=depth) as batches:
                    for batch, raw in zip(
                        batches, data.validation_loaders[source], strict=True
                    ):
                        expected = prepare_denoising_batch(
                            config.model,
                            raw,
                            data.tokenizer.vocab_size,
                            rng,
                            training=False,
                        )
                        self.assert_batches_equal(batch, expected)

    def assert_batches_equal(
        self, batch: DenoisingBatch, expected: DenoisingBatch
    ) -> None:
        """Compare model inputs and token accounting before and after prefetch."""
        torch.testing.assert_close(asdict(batch), asdict(expected), rtol=0, atol=0)
