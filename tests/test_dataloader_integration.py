"""Check the data pipeline on CPU without starting a training run."""

import unittest
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lance
import pyarrow as pa
import torch

from silt.config import PredefinedSplitConfig, TrainingConfig
from silt.data import PackedBatch, TokenBudgetSampler
from silt.data.dataloader import load_training_data
from silt.tokenizers import UnicodeBPE, save_tokenizer
from tests import TINY_CONFIG_PATH, make_test_loader


class TrainingDataTest(unittest.TestCase):
    """Exercise the split, vocabulary, training draws and validation together."""

    def test_sampling_only_changes_training_batches(self) -> None:
        """Use a fixed external vocabulary even when its alphabet differs from training."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.prefetch_depth = 0
        config.token_mixture = {"second": 1e-30}
        # Seed 42 holds out "a" from the three distinct texts.
        tmp = self.enterContext(TemporaryDirectory())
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
        train_batches = iter(data)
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

    def test_custom_source_budgets(self) -> None:
        """Alternate sources deterministically across training and validation passes."""
        tmp = self.enterContext(TemporaryDirectory())
        path = Path(tmp) / "documents.lance"
        lance.write_dataset(
            pa.table(
                {
                    "source": ["a", "b", "a"],
                    "text": ["abcdefgh", "hgfedcba", "v"],
                    "source_split": ["train", "train", "validation"],
                }
            ),
            str(path),
        )
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.split = PredefinedSplitConfig(type="predefined")
        config.tokenizer = Path(tmp)
        config.tokens_per_batch = 2
        config.max_training_tokens = 8
        config.tokenization_workers = 1
        tokenizer = UnicodeBPE(list("abcdefghv"), [])
        save_tokenizer(tokenizer, config.tokenizer / "tokenizer.json")

        def alternate_sources(batch_index: int) -> dict[str, int]:
            """Give the full budget to one source at a time."""
            return {"a" if batch_index % 2 == 0 else "b": 2}

        for depth in (0, 2):
            config.prefetch_depth = depth
            with (
                self.subTest(depth=depth),
                load_training_data(
                    path,
                    source="all",
                    version=1,
                    config=config,
                    sample_token_budget=alternate_sources,
                ) as loader,
            ):
                for _ in range(2):
                    stream = iter(loader)
                    batches = [next(stream)]
                    [(source, validation)] = loader.validation_batches()
                    self.assertEqual(source, "a")
                    self.assertEqual(
                        validation.target_ids.tolist(), tokenizer.encode("v")[1:]
                    )
                    batches.extend(stream)
                    self.assertEqual(
                        [batch.tokens_by_source for batch in batches],
                        [{"a": 2}, {"b": 2}] * 2,
                    )
                    for batch, text in zip(
                        batches, ("ab", "hg", "cd", "fe"), strict=True
                    ):
                        self.assertEqual(
                            batch.target_ids.tolist(), tokenizer.encode(text)[1:-1]
                        )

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
                train_batches = iter(data)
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
        """Mixture draws stay stable across source sizes, duplicate counts and masking."""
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
                config = TrainingConfig.model_validate(base)
                data = load_training_data(path, source="all", version=1, config=config)
                history = []
                for batch in data:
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
        training = {"a": ["abc" * 71, "ab"], "b": ["c", "ba" * 91]}
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.prefetch_depth = 0
        config.tokens_per_batch = 97
        config.token_mixture = {"a": 3, "b": 7}
        shorter = config.model_copy(deep=True)
        shorter.model.context_length = 13
        long_context = make_test_loader(self, tokenizer, config, training=training)
        short_context = make_test_loader(self, tokenizer, shorter, training=training)
        for left, right in zip(
            long_context,
            short_context,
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
        training = {"short": ["x"], "long": ["y" * 112]}
        data = make_test_loader(self, tokenizer, config, training=training)
        counts = Counter()
        expected = {
            name: tokenizer.encode(rows[0])[1:] for name, rows in training.items()
        }
        for batch in data:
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

    def test_preserve_duplicate_frequency(self) -> None:
        """All repeated rows contribute once in each complete permutation."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.prefetch_depth = 0
        config.tokens_per_batch = 2 * 19
        config.max_training_tokens = 3 * config.tokens_per_batch
        tokenizer = UnicodeBPE(list("abcd"), [])
        texts = ["a"] * 16 + list("bcd")
        data = make_test_loader(self, tokenizer, config, training={"chat": texts})
        expected = Counter(tokenizer.encode(text)[1] for text in texts)
        for batch in data:
            self.assertEqual(Counter(batch.target_ids[::2].tolist()), expected)

    def test_validation_packs_whole_samples_per_source(self) -> None:
        """Keep document context and isolate sources across successive loader batches."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.prefetch_depth = 0
        config.split = PredefinedSplitConfig(type="predefined")
        config.tokens_per_batch = 2 * config.model.context_length
        texts = ["x", "a" * 39, "b" * 39, "c" * 39, "d" * 80]
        tmp = self.enterContext(TemporaryDirectory())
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
        training = {"text": texts}
        parallel = make_test_loader(self, tokenizer, config, training=training)
        sync = config.model_copy(update={"prefetch_depth": 0})
        expected = list(make_test_loader(self, tokenizer, sync, training=training))
        self.assertEqual(len(expected), 40)
        before = torch.get_rng_state()
        for batch, reference in zip(parallel, expected, strict=True):
            torch.testing.assert_close(asdict(batch), asdict(reference), rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), before)

    def test_more_sources_than_workers(self) -> None:
        """One worker can serve all sources without changing their order or budgets."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.tokenization_workers = 1
        tokenizer = UnicodeBPE(list("abc"), [])
        training = {"a": ["a" * 100], "b": ["b", "bb"], "c": ["cc"]}
        data = make_test_loader(self, tokenizer, config, training=training)
        sync = config.model_copy(update={"prefetch_depth": 0})
        reference = make_test_loader(self, tokenizer, sync, training=training)
        for actual, expected in zip(data, reference, strict=True):
            self.assertEqual(set(actual.tokens_by_source), set(training))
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
        settings["max_training_tokens"] = 3 * settings["tokens_per_batch"] + 1
        tmp = self.enterContext(TemporaryDirectory())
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
                    "source_split": ["train", "validation"] * 2 + ["train", "train"],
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

        self.enterContext(data)
        rng_state = torch.get_rng_state()
        stream = iter(data)
        actual = [next(stream)]
        # Pause training with ready batches queued and run validation on the same pool.
        early = list(data.validation_batches())
        self.assertEqual([name for name, _ in early], ["a", "b"])
        actual.extend(stream)
        self.assertEqual(len(actual), 4)
        for batch, expected in zip(actual, reference, strict=True):
            self.assertIsInstance(batch, PackedBatch)
            self.assertEqual(batch.num_targets, config.tokens_per_batch)
            self.assertEqual(sum(batch.tokens_by_source.values()), batch.num_targets)
            torch.testing.assert_close(asdict(batch), asdict(expected), rtol=0, atol=0)

        # Interleave two fresh passes after exhausting the first one. Neither
        # the document cursors nor the token pairs may depend on the order of reads.
        left, right = iter(reference), iter(reference)
        for expected in actual:
            for stream in (left, right):
                torch.testing.assert_close(
                    asdict(next(stream)), asdict(expected), rtol=0, atol=0
                )
        self.assertIsNone(next(left, None))
        self.assertIsNone(next(right, None))

        other_noise = list(changed)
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
