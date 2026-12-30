"""Read documents from one version of a Lance dataset and tokenize them on demand."""

from collections import deque
from collections.abc import Generator, Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from itertools import batched, islice
from math import ceil
from multiprocessing import get_context

import lance

from silt.data.documents import read_texts
from silt.tokenizers import Tokenizer

# Each spawned process initializes its own handles before accepting row indices.
_snapshot: lance.LanceDataset
_tokenizer: Tokenizer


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


def _initialize_worker(path: str, version: int, tokenizer: Tokenizer) -> None:
    """Open the selected Lance version and install the tokenizer once per worker."""
    global _snapshot, _tokenizer
    _snapshot = lance.dataset(path, version=version)
    _tokenizer = tokenizer


def _encode_rows(rows: tuple[int, ...]) -> list[list[int]]:
    """Keep raw text local to the worker that reads it."""
    return [_tokenizer.encode(text) for text in read_texts(_snapshot, rows).to_pylist()]


class TokenizationPool:
    """Share one pool of processes across independent streams of document rows."""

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
        self.documents_per_task = documents_per_task
        self.max_tasks_per_source = workers * depth
        self._pool: ProcessPoolExecutor | None = None
        if depth == 0:
            return
        self._pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            initializer=_initialize_worker,
            initargs=(snapshot.uri, snapshot.version, tokenizer),
        )

    def encode_documents(
        self, rows: Iterable[int], *, source_size: int
    ) -> Iterator[list[int]]:
        """Keep a private ordered buffer per source so cold sources stop submitting."""
        if not source_size:
            return
        pool = self._pool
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

    def close(self) -> None:
        """Cancel unused document reads and join the tokenization processes."""
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
