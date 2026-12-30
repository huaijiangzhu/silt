"""Read and encode documents in shared workers, then pack batches in order."""

from collections import deque
from collections.abc import Generator, Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from itertools import batched, islice, repeat
from math import ceil
from multiprocessing import get_context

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


class LoaderWorkers:
    """Share tokenization workers across readers and serialize all packing cursors."""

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
        self.packing_thread: ThreadPoolExecutor | None = None
        if depth == 0:
            return
        self.tokenization_pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            initializer=_open_snapshot,
            initargs=(snapshot.uri, snapshot.version, tokenizer),
        )
        self.packing_thread = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="silt-packing"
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
        """Keep at most depth upcoming batches queued, even during evaluation."""
        thread = self.packing_thread
        if thread is None:
            yield from batches
            return

        requests = (thread.submit(next, batches, None) for _ in repeat(None))
        for batch in prefetch_in_order(requests, self.depth):
            if batch is None:
                return
            yield batch

    def close(self) -> None:
        """Finish the active pack before releasing the workers it depends on."""
        if self.packing_thread is not None:
            self.packing_thread.shutdown(wait=True, cancel_futures=True)
        if self.tokenization_pool is not None:
            self.tokenization_pool.shutdown(wait=True, cancel_futures=True)
