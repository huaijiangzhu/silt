"""Prefetch complete batches with one producer thread per active iterator."""

from collections import deque
from collections.abc import Iterator
from threading import Condition, Thread


class BatchProducer[T](Iterator[T]):
    """Give one thread exclusive access to a batch iterator and queue its results."""

    def __init__(self, batches: Iterator[T], *, depth: int) -> None:
        """Start packing up to depth batches ahead of the consumer."""
        if depth < 1:
            raise ValueError("Batch prefetch depth must be positive")
        self._ready: deque[T] = deque(maxlen=depth)
        self._queue_changed = Condition()
        self._finished = False
        self._error: BaseException | None = None
        self._thread = Thread(
            target=self._produce, args=(batches,), name="silt-packing", daemon=True
        )
        self._thread.start()

    def _produce(self, batches: Iterator[T]) -> None:
        """Wait for space before advancing the readers, including during validation."""
        try:
            while True:
                with self._queue_changed:
                    while not self._finished and len(self._ready) == self._ready.maxlen:
                        self._queue_changed.wait()
                    if self._finished:
                        return

                # Only this thread can fill the free slot. Allow the consumer
                # to take earlier batches while we wait for tokenization.
                batch = next(batches)
                with self._queue_changed:
                    if self._finished:
                        return
                    self._ready.append(batch)
                    self._queue_changed.notify()
        except StopIteration:
            pass
        # Forward every failure across the thread boundary, including cancellation.
        except BaseException as error:  # noqa: BLE001
            with self._queue_changed:
                if not self._finished:
                    self._error = error
        finally:
            with self._queue_changed:
                self._finished = True
                self._queue_changed.notify_all()

    def __next__(self) -> T:
        """Deliver earlier batches before surfacing an error from the producer."""
        with self._queue_changed:
            while not self._ready and not self._finished:
                self._queue_changed.wait()
            if self._ready:
                batch = self._ready.popleft()
                self._queue_changed.notify()
                return batch
            if self._error is not None:
                error, self._error = self._error, None
                raise error
            raise StopIteration

    def close(self) -> None:
        """Wake a full queue and let any in-flight read finish before pool shutdown."""
        with self._queue_changed:
            self._finished = True
            self._ready.clear()
            self._error = None
            self._queue_changed.notify_all()
        self._thread.join()


class BatchPrefetcher:
    """Manage independent batch queues for the lifetime of a loader."""

    def __init__(self, *, depth: int) -> None:
        """Limit how far each active iterator may advance."""
        self.depth = depth
        self._producers: set[BatchProducer] = set()

    def start[T](self, batches: Iterator[T]) -> Iterator[T]:
        """Enable prefetch on the first read, or return the original iterator at depth zero."""
        if self.depth == 0:
            return batches
        return self._consume(batches)

    def _consume[T](self, batches: Iterator[T]) -> Iterator[T]:
        """Release the producer when the consumer finishes or abandons this pass."""
        producer = BatchProducer(batches, depth=self.depth)
        # A paused consumer can outlive the loader. Only the producer should
        # keep the source readers alive until it exits.
        del batches
        self._producers.add(producer)
        try:
            yield from producer
        finally:
            producer.close()
            self._producers.discard(producer)

    def close(self) -> None:
        """Stop any producers whose consumers are still paused."""
        for producer in tuple(self._producers):
            producer.close()
        self._producers.clear()
