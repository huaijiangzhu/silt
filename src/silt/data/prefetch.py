"""Overlap CPU batch preparation with training without reordering the stream."""

from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from silt.data.collator import PackedBatch


@contextmanager
def prefetch_batches(
    batches: Iterable[PackedBatch], *, depth: int
) -> Iterator[Iterator[PackedBatch]]:
    """Prepare up to depth CPU batches ahead and join the worker on exit.

    A single worker owns next() so packing state and RNG draws stay ordered.
    Exceptions surface at the corresponding batch, after earlier results.
    """
    if depth < 0:
        raise ValueError("Prefetch depth must be nonnegative")
    source = iter(batches)
    if depth == 0:
        yield source
        return

    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="silt-prefetch")

    def consume() -> Iterator[PackedBatch]:
        """Replace each consumed future before handing its batch to the model."""
        pending = deque(worker.submit(next, source, None) for _ in range(depth))
        while (batch := pending.popleft().result()) is not None:
            pending.append(worker.submit(next, source, None))
            yield batch

    stream = consume()
    try:
        yield stream
    finally:
        stream.close()
        worker.shutdown(wait=True, cancel_futures=True)
