"""Check batch queue ownership and shutdown while training is paused."""

import unittest
from collections.abc import Iterator, Mapping, Sequence
from multiprocessing import active_children
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, current_thread, main_thread
from unittest.mock import patch

import lance
import numpy as np
import pyarrow as pa

from silt.config import TrainingConfig
from silt.data import PackedBatch, build_next_token_batch
from silt.data.batch_prefetch import BatchPrefetcher, BatchProducer
from silt.data.dataloader import DataLoader
from silt.data.splits import DocumentSplits
from silt.tokenizers import UnicodeBPE
from tests import TINY_CONFIG_PATH


class BatchPrefetchTest(unittest.TestCase):
    """Check independent consumers without relying on wall-clock throughput."""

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
        """Closing the producer releases the input even when the queue is full."""
        released = Event()

        def batches() -> Iterator[int]:
            """Signal when the producer releases the input iterator."""
            try:
                while True:
                    yield 1
            finally:
                released.set()

        prefetcher = BatchPrefetcher(depth=1)
        self.addCleanup(prefetcher.close)
        consumer = prefetcher.start(batches())
        self.assertEqual(next(consumer), 1)
        prefetcher.close()
        self.assertTrue(released.is_set())
        self.assertIsNone(next(consumer, None))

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
            patch("silt.data.batch_iterators.build_next_token_batch", observe),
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
