"""Exercise bounded CPU prefetch without GPU timing assumptions."""

import unittest
from collections.abc import Iterator
from threading import Event, current_thread

import torch

from silt.data import PackedBatch, collate_packed_batch
from silt.data.prefetch import prefetch_batches


class PrefetchTest(unittest.TestCase):
    """Check ordering, backpressure and worker lifetime."""

    def setUp(self) -> None:
        """Use a CPU batch as the unit of work."""
        self.batch = collate_packed_batch([torch.tensor([1, 4, 2])])

    def test_bounded_lookahead(self) -> None:
        """Prepare two more batches while the first is still being processed."""
        ready = Event()
        producers = []

        def produce() -> Iterator[PackedBatch]:
            while True:
                producers.append(current_thread())
                if len(producers) == 3:
                    ready.set()
                yield self.batch

        with prefetch_batches(produce(), depth=2) as batches:
            self.assertIs(next(batches), self.batch)
            self.assertTrue(ready.wait(timeout=5))
        self.assertEqual(len(producers), 3)
        self.assertEqual(len(set(producers)), 1)
        self.assertIsNot(producers[0], current_thread())
        self.assertFalse(producers[0].is_alive())

    def test_synchronous(self) -> None:
        """A zero depth reads just the requested item on the calling thread."""
        source = iter([self.batch, self.batch])
        with prefetch_batches(source, depth=0) as batches:
            self.assertIs(batches, source)
            self.assertIs(next(batches), self.batch)
        self.assertIs(next(source), self.batch)

    def test_finite_streams(self) -> None:
        """Retain order and partial tails even with more slots than items."""
        items = [collate_packed_batch([torch.tensor([1, i, 2])]) for i in range(4, 9)]
        for depth in (1, 2, 8):
            for count in (0, 1, 5):
                with (
                    self.subTest(depth=depth, count=count),
                    prefetch_batches(items[:count], depth=depth) as batches,
                ):
                    self.assertEqual(
                        [b.input_ids[1].item() for b in batches],
                        list(range(4, 4 + count)),
                    )

    def test_producer_error(self) -> None:
        """Deliver valid batches before a failure and propagate its original error."""

        def produce() -> Iterator[PackedBatch]:
            yield self.batch
            raise ValueError("failed to tokenize")

        with (
            self.assertRaisesRegex(ValueError, "failed to tokenize"),
            prefetch_batches(produce(), depth=2) as batches,
        ):
            self.assertIs(next(batches), self.batch)
            next(batches)

    def test_consumer_error(self) -> None:
        """Join the producer when the training loop fails."""
        producers = []

        def produce() -> Iterator[PackedBatch]:
            while True:
                producers.append(current_thread())
                yield self.batch

        with (
            self.assertRaisesRegex(RuntimeError, "step failed"),
            prefetch_batches(produce(), depth=2) as batches,
        ):
            next(batches)
            raise RuntimeError("step failed")
        self.assertFalse(producers[0].is_alive())
