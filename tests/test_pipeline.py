"""Check the data pipeline on CPU without starting a training run."""

import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lance
import pyarrow as pa
import torch
from torch.utils.data import DataLoader

from silt.config import PredefinedSplitConfig, TrainingConfig
from silt.data import PackedBatch
from silt.data.diffusion import DenoisingBatch
from silt.data.pipeline import load_training_data
from silt.tokenizers import UnicodeBPE, save_tokenizer
from tests import TINY_CONFIG_PATH


class TrainingDataTest(unittest.TestCase):
    """Exercise the split, vocabulary, training epochs and validation together."""

    def test_sampling_only_changes_training_batches(self) -> None:
        """Use a fixed external vocabulary even when its alphabet differs from training."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.prefetch_depth = 0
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
        train_batches = iter(data.training_loader)
        for _ in range(2):
            training = next(train_batches)
            self.assertEqual(
                training.tokens_by_source, {"first": config.tokens_per_batch}
            )
            self.assertEqual(
                training.target_ids.tolist(),
                tokenizer.encode("b")[1:] * (config.tokens_per_batch // 2),
            )
            validation = list(data.validation_batches())
            self.assertEqual([source for source, _ in validation], ["second", "first"])
            for _, batch in validation:
                self.assertEqual(batch.target_ids.tolist(), tokenizer.encode("a")[1:])

    def test_online_tokenization(self) -> None:
        """A long draw feeds successive batches without touching another source or validation."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.prefetch_depth = 0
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
                train_batches = iter(data.training_loader)
                first = next(train_batches)
                second = next(train_batches)
                encode.assert_called_once_with(data.tokenizer, text)
                next(train_batches)
                self.assertEqual(encode.call_count, 2)
                next(data.validation_batches())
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
                max_training_tokens=32 * 64,
                prefetch_depth=0,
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
                for batch in data.training_loader:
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
                self.assertEqual(len(history), 32)
                draws.append(history)
            self.assertTrue(any(len(batch) == 2 for batch in draws[0]))
            self.assertEqual(draws[0], draws[1])

    def test_validation_source_boundary_inside_loader_batch(self) -> None:
        """Keep document context and isolate sources across successive loader batches."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.prefetch_depth = 0
        config.split = PredefinedSplitConfig(type="predefined")
        config.tokens_per_batch = 2 * config.model.context_length
        texts = ["x", "a" * 39, "b" * 39, "c" * 39, "d" * 80]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.lance"
            lance.write_dataset(
                pa.table(
                    {
                        "source": ["a", "a", "a", "a", "b"],
                        "text": texts,
                        "source_split": ["train"] + ["validation"] * 4,
                    }
                ),
                str(path),
            )
            config.tokenizer = Path(tmp)
            tokenizer = UnicodeBPE(list("xabcd"), [])
            save_tokenizer(tokenizer, Path(tmp) / "tokenizer.json")
            data = load_training_data(path, source="all", version=1, config=config)
            settings = config.model_dump()
            settings["model"].update(
                type="mixed_block_diffusion",
                tokens_per_block=4,
                training_block_sizes=[1, 4, 8],
            )
            mixed = load_training_data(
                path,
                source="all",
                version=1,
                config=TrainingConfig.model_validate(settings),
            )
        batches = list(data.validation_batches())
        with patch(
            "silt.data.diffusion.masking.sample_block_sizes",
            side_effect=AssertionError("validation must not sample block sizes"),
        ):
            for (source, expected), (other, actual) in zip(
                batches, mixed.validation_batches(), strict=True
            ):
                self.assertEqual(source, other)
                self.assertIsInstance(actual, PackedBatch)
                torch.testing.assert_close(
                    asdict(actual), asdict(expected), rtol=0, atol=0
                )
        self.assertEqual(
            [(s, b.num_targets) for s, b in batches],
            [("a", 80), ("a", 40), ("b", 64), ("b", 17)],
        )
        for source, batch in batches:
            self.assertEqual(batch.tokens_by_source, {source: batch.num_targets})
        self.assertEqual(batches[0][1].packing.sample_offsets.tolist(), [0, 40, 80])
        targets = torch.cat([b.target_ids for _, b in batches])
        self.assertEqual(
            targets.tolist(),
            [t for text in texts[1:] for t in tokenizer.encode(text)[1:]],
        )

    def test_prefetched_denoising_batches(self) -> None:
        """Prefetch preserves noisy training inputs and clean next-token validation."""
        settings = TrainingConfig.model_validate_json(
            TINY_CONFIG_PATH.read_bytes()
        ).model_dump()
        settings["model"].update(
            type="mixed_block_diffusion",
            tokens_per_block=4,
            training_block_sizes=[1, 4, 8],
        )
        settings["split"] = {"type": "predefined"}
        settings["max_training_tokens"] = 3 * settings["tokens_per_batch"] + 1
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
            config.prefetch_depth = 0
            reference = load_training_data(path, source="all", version=1, config=config)

            settings["seeds"]["diffusion_noise"] = 123
            settings["prefetch_depth"] = 0
            changed = load_training_data(
                path,
                source="all",
                version=1,
                config=TrainingConfig.model_validate(settings),
            )

        self.assertIsInstance(data.training_loader, DataLoader)
        self.assertEqual(data.training_loader.batch_size, 2)
        self.assertEqual(data.training_loader.num_workers, 1)
        self.assertEqual(data.training_loader.prefetch_factor, 2)
        self.assertEqual(reference.training_loader.num_workers, 0)
        self.assertEqual(
            data.validation_loader.batch_size, data.training_loader.batch_size
        )
        self.assertTrue(data.validation_loader.persistent_workers)

        rng_state = torch.get_rng_state()
        actual = list(data.training_loader)
        self.assertEqual(len(actual), 4)
        for batch, expected in zip(actual, reference.training_loader, strict=True):
            self.assertIsInstance(batch, DenoisingBatch)
            self.assertEqual(batch.num_targets, config.tokens_per_batch)
            self.assertEqual(sum(batch.tokens_by_source.values()), batch.num_targets)
            torch.testing.assert_close(asdict(batch), asdict(expected), rtol=0, atol=0)

        other_noise = list(changed.training_loader)
        self.assertEqual(
            [b.tokens_by_source for b in actual],
            [b.tokens_by_source for b in other_noise],
        )
        self.assertFalse(torch.equal(actual[0].input_ids, other_noise[0].input_ids))

        expected_pass = list(reference.validation_batches())
        for _ in range(2):
            sources = []
            for (source, batch), (other, expected) in zip(
                data.validation_batches(), expected_pass, strict=True
            ):
                self.assertIsInstance(batch, PackedBatch)
                self.assertEqual(batch.tokens_by_source, {source: 25})
                sources.append(source)
                self.assertEqual(source, other)
                torch.testing.assert_close(
                    asdict(batch), asdict(expected), rtol=0, atol=0
                )
            self.assertEqual(sources, ["a", "b"])
        torch.testing.assert_close(torch.get_rng_state(), rng_state)
