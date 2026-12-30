"""Exercise ordered buffers, worker failures and shutdown with real spawned processes."""

import unittest
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future
from multiprocessing import active_children
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, current_thread, main_thread
from unittest.mock import Mock, patch

import lance
import numpy as np
import pyarrow as pa

from silt.config import PredefinedSplitConfig, TrainingConfig
from silt.data import PackedBatch, build_next_token_batch
from silt.data.pipeline import DataLoader, load_training_data
from silt.data.prefetch import BatchProducer, LoaderWorkers, prefetch_in_order
from silt.data.splits import DocumentSplits
from silt.tokenizers import UnicodeBPE, save_tokenizer
from tests import TINY_CONFIG_PATH, make_test_loader


class FailingTokenizer(UnicodeBPE):
    """Fail on one known document inside a worker."""

    def encode(self, text: str) -> list[int]:
        """Leave the other source usable after a failed task."""
        if text == "bad":
            raise ValueError("cannot encode fixture")
        return super().encode(text)


class PrefetchTest(unittest.TestCase):
    """Verify independent buffers without relying on wall-clock throughput."""

    def test_order_and_backpressure(self) -> None:
        """Later results can be ready first. Only consumption frees a slot."""
        submitted: list[Future[int]] = []

        def requests() -> Iterator[Future[int]]:
            """Finish the first two requests in reverse order."""
            while True:
                task = Future()
                submitted.append(task)
                if len(submitted) == 2:
                    task.set_result(2)
                    submitted[0].set_result(1)
                yield task

        results = prefetch_in_order(requests(), depth=2)
        self.assertEqual(len(submitted), 0)
        self.assertEqual(next(results), 1)
        self.assertEqual(len(submitted), 3)
        self.assertEqual(next(results), 2)
        self.assertEqual(len(submitted), 4)
        results.close()
        self.assertTrue(all(task.cancelled() for task in submitted[2:]))

    def test_idle_buffer_leaves_worker_available(self) -> None:
        """A stalled source must neither submit more reads nor occupy the only worker."""
        tmp = self.enterContext(TemporaryDirectory())
        snapshot = lance.write_dataset(
            pa.table({"text": list("abcde")}), str(Path(tmp) / "test.lance")
        )
        tokenizer = UnicodeBPE(list("abcde"), [])
        pool = LoaderWorkers(
            snapshot, tokenizer, workers=1, documents_per_task=1, depth=2
        )
        self.addCleanup(pool.close)
        draws = []

        def slow_source() -> Iterator[int]:
            """Record every row for which the loader has requested work."""
            while True:
                for row in range(4):
                    draws.append(row)
                    yield row

        cold = pool.encode_documents(slow_source(), source_size=4)
        hot = pool.encode_documents([4] * 12, source_size=1)
        self.assertEqual(next(cold), tokenizer.encode("a"))
        self.assertEqual(list(hot), [tokenizer.encode("e")] * 12)
        self.assertEqual(draws, [0, 1, 2])
        self.assertEqual(next(cold), tokenizer.encode("b"))
        self.assertEqual(draws, [0, 1, 2, 3])

    def test_worker_failure(self) -> None:
        """Surface the worker exception to the consumer and release queued work."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.tokenization_workers = 1
        data = make_test_loader(
            self,
            FailingTokenizer(["a"], []),
            config,
            training={"x": ["bad"]},
            validation={"x": ["a"]},
        )
        with self.assertRaisesRegex(ValueError, "cannot encode fixture"):
            next(iter(data))
        self.assertEqual([b.num_targets for _, b in data.validation_batches()], [2])

    def test_error_follows_already_packed_batches(self) -> None:
        """Even an early producer failure must reach the consumer in order."""
        failed = Event()

        def batches() -> Iterator[int]:
            """Fail before the consumer asks for the first completed batch."""
            yield 0
            yield 1
            failed.set()
            raise ValueError("failed to pack batch 2")

        producer = BatchProducer(batches(), depth=3)
        self.addCleanup(producer.close)
        self.assertTrue(failed.wait(timeout=5))
        self.assertEqual(next(producer), 0)
        self.assertEqual(next(producer), 1)
        with self.assertRaisesRegex(ValueError, "failed to pack batch 2"):
            next(producer)
        self.assertIsNone(next(producer, None))

    def test_paused_consumer_releases_input_on_shutdown(self) -> None:
        """Keeping the consumer alive must not keep its input or pending reads alive."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        loader = make_test_loader(
            self, UnicodeBPE(["a"], []), config, training={"a": ["a"]}
        )
        released = Event()

        def batches() -> Iterator[int]:
            """Signal when the producer releases the input iterator."""
            try:
                while True:
                    yield 1
            finally:
                released.set()

        consumer = loader.workers.prefetch(batches())
        self.assertEqual(next(consumer), 1)
        loader.workers.close()
        self.assertTrue(released.is_set())
        self.assertIsNone(next(consumer, None))

    def test_invalid_budget_fails_before_reading(self) -> None:
        """A malformed sampler cannot partially consume a batch."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.prefetch_depth = 0
        config.tokens_per_batch = 2
        tokenizer = UnicodeBPE(["a"], [])
        tmp = self.enterContext(TemporaryDirectory())
        snapshot = lance.write_dataset(
            pa.table({"text": ["a"]}), str(Path(tmp) / "test.lance")
        )
        splits = DocumentSplits(
            training={"a": np.array([0]), "b": np.array([0])}, validation={}
        )
        for allocation, error in [
            ({"a": 1, "missing": 1}, "Unknown training source"),
            ({"a": 3, "b": -1}, "nonnegative integer"),
            ({"a": 1.5, "b": 0.5}, "nonnegative integer"),
            ({"a": True, "b": True}, "nonnegative integer"),
            ({"a": 1}, "expected 2"),
        ]:
            with (
                self.subTest(allocation=allocation),
                DataLoader(
                    snapshot,
                    tokenizer,
                    splits,
                    config,
                    sample_token_budget=Mock(return_value=allocation),
                ) as loader,
                patch.object(tokenizer, "encode") as encode,
                self.assertRaisesRegex(ValueError, error),
            ):
                next(iter(loader))
            encode.assert_not_called()

    def test_packing_and_early_exit(self) -> None:
        """Validate while training is backpressured, then exit with its queue full."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.tokenization_workers = 1
        config.prefetch_depth = 2
        config.tokens_per_batch = 4
        before = set(active_children())
        training_threads = []
        validation_threads = []
        full = Event()

        def observe(samples: Mapping[str, Sequence[Sequence[int]]]) -> PackedBatch:
            """Track the thread and the number of batches produced while paused."""
            batch = build_next_token_batch(samples)
            if "val" in samples:
                validation_threads.append(current_thread())
                return batch
            training_threads.append(current_thread())
            if len(training_threads) == 1 + config.prefetch_depth:
                full.set()
            return batch

        tmp = self.enterContext(TemporaryDirectory())
        snapshot = lance.write_dataset(
            pa.table({"text": ["aaaa", "a"]}), str(Path(tmp) / "test.lance")
        )
        splits = DocumentSplits(
            training={"a": np.array([0])}, validation={"val": np.array([1])}
        )
        with (
            patch("silt.data.pipeline.build_next_token_batch", observe),
            DataLoader(snapshot, UnicodeBPE(["a"], []), splits, config) as loader,
        ):
            training = iter(loader)
            self.assertEqual(next(training).num_targets, 4)
            self.assertTrue(set(active_children()) - before)
            self.assertTrue(full.wait(timeout=5))
            self.assertEqual(
                [b.num_targets for _, b in loader.validation_batches()], [2]
            )
            self.assertEqual(len(set(training_threads)), 1)
            self.assertNotIn(validation_threads[0], training_threads)
            self.assertFalse(validation_threads[0].is_alive())
        self.assertIsNone(next(training, None))
        self.assertTrue(set(active_children()).issubset(before))
        self.assertEqual(len(training_threads), 1 + config.prefetch_depth)
        self.assertTrue(
            all(t is not main_thread() and not t.is_alive() for t in training_threads)
        )

    def test_pinned_snapshot_after_delete_and_overwrite(self) -> None:
        """Use logical positions of live rows before source filtering in every worker."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.split = PredefinedSplitConfig(type="predefined")
        config.tokens_per_batch = 4
        config.max_training_tokens = 4
        config.tokenization_workers = 1
        tokenizer = UnicodeBPE(list("abcd"), [])
        with TemporaryDirectory() as tmp:
            config.tokenizer = Path(tmp)
            save_tokenizer(tokenizer, config.tokenizer / "tokenizer.json")
            path = str(Path(tmp) / "test.lance")
            rows = pa.table(
                {
                    "source": ["gone", "x", "y", "x", "x"],
                    "text": ["deleted", "a", "ignored", "b", "c"],
                    "source_split": ["train"] * 4 + ["validation"],
                }
            )
            snapshot = lance.write_dataset(rows, path)
            snapshot.delete("source = 'gone'")
            with load_training_data(
                path, source="x", version=None, config=config
            ) as loader:
                self.assertEqual(loader.splits.training["x"].tolist(), [0, 2])
                self.assertEqual(loader.splits.validation["x"].tolist(), [3])
                # No worker has opened the snapshot yet.
                lance.write_dataset(
                    rows.set_column(1, "text", pa.array(["d"] * 5)),
                    path,
                    mode="overwrite",
                )
                batch = next(iter(loader))
                self.assertCountEqual(
                    batch.target_ids.tolist(),
                    tokenizer.encode("a")[1:] + tokenizer.encode("b")[1:],
                )
                self.assertEqual(
                    next(loader.validation_batches())[1].target_ids.tolist(),
                    tokenizer.encode("c")[1:],
                )
