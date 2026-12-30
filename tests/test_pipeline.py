"""Check the data pipeline on CPU without starting a training run."""

import unittest
from collections import Counter
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lance
import pyarrow as pa
import torch
from torch.utils.data import DataLoader

from silt.config import PredefinedSplitConfig, TrainingConfig
from silt.data import PackedBatch, TokenBudgetSampler
from silt.data.pipeline import TrainingData, load_training_data
from silt.data.splits import DocumentSplits
from silt.tokenizers import UnicodeBPE, save_tokenizer
from tests import TINY_CONFIG_PATH


class TrainingDataTest(unittest.TestCase):
    """Exercise the split, vocabulary, training draws and validation together."""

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
        train_batches = data.training_batches()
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
                train_batches = data.training_batches()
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
        """Mixture draws stay stable across source sizes, reweighting duplicates and masking."""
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
                tokens_per_batch=67,
                max_training_tokens=32 * 67,
                prefetch_depth=0,
            )
            base["model"]["context_length"] = 21
            base["tokenizer"] = Path(tmp)
            save_tokenizer(UnicodeBPE(list("abcde"), []), Path(tmp) / "tokenizer.json")
            draws = []
            for mixed in (False, True):
                if mixed:
                    base["model"]["context_length"] = 16
                    base["objective"] = {
                        "type": "masked_block_denoising",
                        "noise_seed": 45,
                        "block_sizes": [1, 4, 8],
                    }
                    base["document_selection"]["default"] = {
                        "type": "downsample_duplicates",
                        "exponent": 1.0,
                    }
                config = TrainingConfig.model_validate(base)
                data = load_training_data(path, source="all", version=1, config=config)
                history = []
                for batch in data.training_batches():
                    history.append(batch.tokens_by_source)
                    self.assertEqual(sum(batch.tokens_by_source.values()), 67)
                    self.assertEqual(batch.num_targets, 67)
                    self.assertIsInstance(batch, PackedBatch)
                    self.assertLessEqual(
                        batch.sample_offsets.diff().max().item(),
                        config.max_targets_per_sample,
                    )
                    self.assertEqual(batch.input_ids.shape, batch.target_ids.shape)
                self.assertEqual(len(history), 32)
                draws.append(history)
            expected = TokenBudgetSampler(
                {"a": 3, "b": 7},
                tokens_per_batch=67,
                seed=config.seeds.source_selection,
            )
            self.assertEqual(draws[0], [expected.sample(i) for i in range(32)])
            self.assertEqual(draws[0], draws[1])

    def test_context_length_only_changes_sample_boundaries(self) -> None:
        """Keep the same stream of token pairs even across different document cuts."""
        tokenizer = UnicodeBPE(list("abc"), [])
        splits = DocumentSplits(
            training={"a": ["abc" * 71, "ab"], "b": ["c", "ba" * 91]},
            validation={},
        )
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.prefetch_depth = 0
        config.tokens_per_batch = 97
        config.token_mixture = {"a": 3, "b": 7}
        shorter = config.model_copy(deep=True)
        shorter.model.context_length = 13
        long_context = TrainingData(tokenizer, splits, 1, config)
        short_context = TrainingData(tokenizer, splits, 1, shorter)
        for left, right in zip(
            long_context.training_batches(),
            short_context.training_batches(),
            strict=True,
        ):
            self.assertEqual(left.tokens_by_source, right.tokens_by_source)
            torch.testing.assert_close(left.input_ids, right.input_ids)
            torch.testing.assert_close(left.target_ids, right.target_ids)
            self.assertGreater(len(right.sample_offsets), len(left.sample_offsets))
            self.assertLessEqual(right.sample_offsets.diff().max().item(), 13)

    def test_target_ratios(self) -> None:
        """A short and a long source contribute the requested share of real targets."""
        tokenizer = UnicodeBPE(["x", "y"], [])
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.token_mixture = {"long": 7, "short": 3, "unselected": 1e6}
        config.max_training_tokens = 512 * config.tokens_per_batch
        config.prefetch_depth = 0
        splits = DocumentSplits(
            training={"short": ["x"], "long": ["y" * 112]}, validation={}
        )
        data = TrainingData(tokenizer, splits, 1, config)
        counts = Counter()
        expected = {
            name: tokenizer.encode(rows[0])[1:]
            for name, rows in splits.training.items()
        }
        for batch in data.training_batches():
            start = 0
            for name, count in batch.tokens_by_source.items():
                tokens = expected[name]
                offset = counts[name] % len(tokens)
                actual = batch.target_ids[start : start + count].tolist()
                self.assertEqual(
                    actual, [tokens[(offset + i) % len(tokens)] for i in range(count)]
                )
                start += count
                counts[name] += count
            self.assertEqual(start, config.tokens_per_batch)
        self.assertEqual(counts.total(), config.max_training_tokens)
        self.assertAlmostEqual(counts["short"] / counts.total(), 0.3, delta=0.01)

    def test_source_local_selection(self) -> None:
        """Changing eligibility in one source leaves the mixture and other rows alone."""
        settings = TrainingConfig.model_validate_json(
            TINY_CONFIG_PATH.read_bytes()
        ).model_dump()
        settings.update(
            max_training_tokens=128 * 64,
            token_mixture={"chat": 0.3, "posts": 0.7},
            prefetch_depth=0,
        )
        rows = {
            "chat": ["a"] * 16 + list("bcdefgh"),
            "posts": ["i" * 145, "j", "k" * 9, "l" * 32],
        }
        tokenizer = UnicodeBPE(list("abcdefghijkl"), [])
        splits = DocumentSplits(training=rows, validation={"chat": ["a", "a"]})
        baseline = TrainingData(
            tokenizer, splits, 1, TrainingConfig.model_validate(settings)
        )
        settings["document_selection"]["by_source"] = {
            "chat": {"type": "downsample_duplicates", "exponent": 0.5}
        }
        changed = TrainingData(
            tokenizer, splits, 1, TrainingConfig.model_validate(settings)
        )
        with patch("silt.data.sampler.Counter", wraps=Counter) as count_texts:
            original = list(baseline.training_batches())
            count_texts.assert_not_called()
            filtered = list(changed.training_batches())
            next(changed.training_batches())
            count_texts.assert_called_once_with(rows["chat"])
        repeated_id = tokenizer.encode("a")[1]
        for old, new in zip(original, filtered, strict=True):
            self.assertEqual(old.tokens_by_source, new.tokens_by_source)
            self.assertEqual(set(old.tokens_by_source), set(rows))
            first_post = old.tokens_by_source["chat"]
            torch.testing.assert_close(
                old.target_ids[first_post:], new.target_ids[first_post:]
            )
            torch.testing.assert_close(
                old.input_ids[first_post:], new.input_ids[first_post:]
            )

        def num_repeats(batches: list[PackedBatch]) -> int:
            """Only the repeated chat row contains this token."""
            return sum((b.target_ids == repeated_id).sum().item() for b in batches)

        self.assertLess(num_repeats(filtered), num_repeats(original))
        # Adding a source before "posts" must not renumber the existing RNG streams.
        extra = DocumentSplits(
            training={**rows, "articles": ["i"]}, validation=splits.validation
        )
        expanded = TrainingData(tokenizer, extra, 1, changed.config)
        for name in rows:
            before = changed.document_samplers[name]
            after = expanded.document_samplers[name]
            self.assertEqual(list(islice(before, 100)), list(islice(after, 100)))

    def test_validation_packs_whole_samples_per_source(self) -> None:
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
            settings["objective"] = {
                "type": "masked_block_denoising",
                "noise_seed": 45,
                "block_sizes": [1, 4, 8],
            }
            mixed = load_training_data(
                path,
                source="all",
                version=1,
                config=TrainingConfig.model_validate(settings),
            )
        batches = list(data.validation_batches())
        for (source, expected), (other, actual) in zip(
            batches, mixed.validation_batches(), strict=True
        ):
            self.assertEqual(source, other)
            self.assertIsInstance(actual, PackedBatch)
            torch.testing.assert_close(asdict(actual), asdict(expected), rtol=0, atol=0)
        self.assertEqual(
            [(s, b.num_targets) for s, b in batches],
            [("a", 120), ("b", 81)],
        )
        for source, batch in batches:
            self.assertEqual(batch.tokens_by_source, {source: batch.num_targets})
        self.assertEqual(batches[0][1].sample_offsets.tolist(), [0, 40, 80, 120])
        self.assertEqual(batches[1][1].sample_offsets.tolist(), [0, 64, 81])
        targets = torch.cat([b.target_ids for _, b in batches])
        self.assertEqual(
            targets.tolist(),
            [t for text in texts[1:] for t in tokenizer.encode(text)[1:]],
        )

    def test_parallel_tokenization_preserves_document_order(self) -> None:
        """Interleave differently sized draws across worker tasks and context cuts."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.model.context_length = 7
        config.tokens_per_batch = 23
        config.max_training_tokens = 40 * config.tokens_per_batch
        config.tokenization_workers = 2
        config.documents_per_tokenization_batch = 3
        texts = ["xy" * 89, "abc", "😀", "abc", "xyz", "x" * 13, "a", "中文", "bc"]
        tokenizer = UnicodeBPE(list("abcxyz"), [])
        splits = DocumentSplits(training={"text": texts}, validation={})
        parallel = TrainingData(tokenizer, splits, 1, config)
        sync = config.model_copy(update={"prefetch_depth": 0})
        expected = list(TrainingData(tokenizer, splits, 1, sync).training_batches())
        self.assertEqual(len(expected), 40)
        before = torch.get_rng_state()
        for batch, reference in zip(parallel.training_batches(), expected, strict=True):
            torch.testing.assert_close(asdict(batch), asdict(reference), rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), before)

    def test_more_sources_than_workers(self) -> None:
        """Synchronous sources still receive exactly their share of the batch."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.tokenization_workers = 1
        tokenizer = UnicodeBPE(list("abc"), [])
        splits = DocumentSplits(
            training={"a": ["a" * 100], "b": ["b", "bb"], "c": ["cc"]}, validation={}
        )
        data = TrainingData(tokenizer, splits, 1, config)
        sync = config.model_copy(update={"prefetch_depth": 0})
        reference = TrainingData(tokenizer, splits, 1, sync)
        for actual, expected in zip(
            data.training_batches(), reference.training_batches(), strict=True
        ):
            self.assertEqual(set(actual.tokens_by_source), set(splits.training))
            torch.testing.assert_close(asdict(actual), asdict(expected), rtol=0, atol=0)

    def test_prefetched_clean_batches(self) -> None:
        """Prefetch always returns clean pairs, independent of the objective and its seed."""
        settings = TrainingConfig.model_validate_json(
            TINY_CONFIG_PATH.read_bytes()
        ).model_dump()
        settings["objective"] = {
            "type": "masked_block_denoising",
            "noise_seed": 45,
            "block_sizes": [1, 4, 8],
        }
        settings["split"] = {"type": "predefined"}
        settings["document_selection"]["default"] = {
            "type": "downsample_duplicates",
            "exponent": 0.5,
        }
        settings["max_training_tokens"] = 3 * settings["tokens_per_batch"] + 1
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.lance"
            lance.write_dataset(
                pa.table(
                    {
                        "source": ["a", "a", "b", "b", "a", "a"],
                        "text": [
                            "ab" * 10,
                            "aa" * 12,
                            "ba" * 10,
                            "bb" * 12,
                            "ab" * 10,
                            "ba" * 27,
                        ],
                        "source_split": ["train", "validation"] * 2
                        + ["train", "train"],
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

            settings["objective"]["noise_seed"] = 123
            settings["prefetch_depth"] = 0
            changed = load_training_data(
                path,
                source="all",
                version=1,
                config=TrainingConfig.model_validate(settings),
            )

        self.assertIsInstance(data.validation_loader, DataLoader)
        self.assertEqual(
            data.validation_loader.batch_size, config.documents_per_tokenization_batch
        )
        self.assertEqual(data.validation_loader.num_workers, 1)
        self.assertEqual(data.validation_loader.prefetch_factor, 2)
        self.assertEqual(reference.validation_loader.num_workers, 0)
        self.assertTrue(data.validation_loader.persistent_workers)

        rng_state = torch.get_rng_state()
        with patch("silt.data.pipeline.DataLoader", wraps=DataLoader) as loader:
            actual = list(data.training_batches())
            self.assertEqual(
                sum(c.kwargs["num_workers"] for c in loader.call_args_list),
                config.tokenization_workers,
            )
            for call, texts in zip(
                loader.call_args_list, data.splits.training.values(), strict=True
            ):
                self.assertEqual(call.kwargs["prefetch_factor"], 2)
                self.assertEqual(
                    call.kwargs["batch_size"],
                    min(len(texts), config.documents_per_tokenization_batch),
                )
        self.assertEqual(len(actual), 4)
        for batch, expected in zip(actual, reference.training_batches(), strict=True):
            self.assertIsInstance(batch, PackedBatch)
            self.assertEqual(batch.num_targets, config.tokens_per_batch)
            self.assertEqual(sum(batch.tokens_by_source.values()), batch.num_targets)
            torch.testing.assert_close(asdict(batch), asdict(expected), rtol=0, atol=0)

        # Interleave two fresh passes after exhausting the first one. Neither
        # the document cursors nor the token pairs may depend on the order of reads.
        left, right = reference.training_batches(), reference.training_batches()
        for expected in actual:
            for stream in (left, right):
                torch.testing.assert_close(
                    asdict(next(stream)), asdict(expected), rtol=0, atol=0
                )
        self.assertIsNone(next(left, None))
        self.assertIsNone(next(right, None))

        other_noise = list(changed.training_batches())
        self.assertEqual(
            [b.tokens_by_source for b in actual],
            [b.tokens_by_source for b in other_noise],
        )
        for left, right in zip(actual, other_noise, strict=True):
            torch.testing.assert_close(asdict(left), asdict(right), rtol=0, atol=0)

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
