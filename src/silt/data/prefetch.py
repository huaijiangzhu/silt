"""Read and encode documents in shared workers, then pack batches in order."""

from collections import deque
from collections.abc import Generator, Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from itertools import batched, islice
from math import ceil
from multiprocessing import get_context
from threading import Condition, Thread

import lance

from silt.data.documents import read_texts
from silt.tokenizers import Tokenizer


def prefetch_in_order[T](
    requests: Iterable[Future[T]], depth: int
) -> Generator[T, None, None]:
    """Submit bounded work and consume in submission order, including failures."""
    tasks = iter(requests)
    pending = deque()
    try:
        pending.extend(islice(tasks, depth))
        while pending:
            result = pending.popleft().result()
            if (task := next(tasks, None)) is not None:
                pending.append(task)
            yield result
    finally:
        for task in pending:
            task.cancel()


def _open_snapshot(path: str, version: int, tokenizer: Tokenizer) -> None:
    """Open the pinned snapshot once in each spawned worker."""
    global _snapshot, _tokenizer
    _snapshot = lance.dataset(path, version=version)
    _tokenizer = tokenizer


def _encode_rows(rows: tuple[int, ...]) -> list[list[int]]:
    """Keep raw text local to the worker that reads it."""
    return [_tokenizer.encode(text) for text in read_texts(_snapshot, rows).to_pylist()]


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


class LoaderWorkers:
    """Share tokenization processes across independent training and validation passes."""

    def __init__(
        self,
        snapshot: lance.LanceDataset,
        tokenizer: Tokenizer,
        *,
        workers: int,
        documents_per_task: int,
        depth: int,
    ) -> None:
        """Start workers lazily, using spawn even when CUDA is already initialized."""
        self.snapshot = snapshot
        self.tokenizer = tokenizer
        self.depth = depth
        self.documents_per_task = documents_per_task
        self.max_tasks_per_source = workers * depth
        self.tokenization_pool: ProcessPoolExecutor | None = None
        self._producers: set[BatchProducer] = set()
        if depth == 0:
            return
        self.tokenization_pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            initializer=_open_snapshot,
            initargs=(snapshot.uri, snapshot.version, tokenizer),
        )

    def encode_documents(
        self, rows: Iterable[int], *, source_size: int
    ) -> Iterator[list[int]]:
        """Keep a private ordered buffer per source so cold sources stop submitting."""
        pool = self.tokenization_pool
        if pool is None:
            for row in rows:
                text = read_texts(self.snapshot, [row])[0].as_py()
                yield self.tokenizer.encode(text)
            return

        # A busy source can use the whole pool. For a tiny source, bound the
        # number of queued requests by the tasks in one permutation.
        batch_size = min(source_size, self.documents_per_task)
        capacity = min(ceil(source_size / batch_size), self.max_tasks_per_source)
        requests = (
            pool.submit(_encode_rows, group) for group in batched(rows, batch_size)
        )
        for documents in prefetch_in_order(requests, capacity):
            yield from documents

    def prefetch[T](self, batches: Iterator[T]) -> Iterator[T]:
        """Give each active pass its own queue so a paused pass cannot block another."""
        if self.depth == 0:
            yield from batches
            return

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
        """Stop even partially consumed passes before shutting down tokenization."""
        for producer in tuple(self._producers):
            producer.close()
        self._producers.clear()
        if self.tokenization_pool is not None:
            self.tokenization_pool.shutdown(wait=True, cancel_futures=True)
