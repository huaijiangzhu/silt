"""Turn source readers into model batches, with independent state for each pass."""

from collections import deque
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from numbers import Integral

from silt.data.packing import PackedBatch, SampleReader, build_next_token_batch

type SampleTokenBudget = Callable[[int], Mapping[str, int]]


@dataclass
class TrainingBatchIterator(Iterator[PackedBatch]):
    """Own the next batch index and each source's document cursor for one pass."""

    readers: Mapping[str, SampleReader]
    sample_token_budget: SampleTokenBudget
    tokens_per_batch: int
    training_steps: int
    batch_index: int = field(default=0, init=False)

    def __next__(self) -> PackedBatch:
        """Fill one allocation, keeping unfinished documents for the next batch."""
        if self.batch_index >= self.training_steps:
            raise StopIteration
        token_budget_by_source = self._allocate_tokens_by_source()
        samples_by_source = {
            name: self.readers[name].read_samples(budget, split_to_fit=True)
            for name, budget in token_budget_by_source.items()
        }
        batch = build_next_token_batch(samples_by_source)
        self.batch_index += 1
        return batch

    def _allocate_tokens_by_source(self) -> dict[str, int]:
        """Check the entire allocation before advancing any source reader."""
        try:
            budget = self.sample_token_budget(self.batch_index)
        except StopIteration as error:
            raise RuntimeError(
                f"Token budget sampler stopped before batch {self.batch_index}"
            ) from error
        counts = {}
        for name, count in budget.items():
            if name not in self.readers:
                raise ValueError(
                    f"Unknown training source {name!r} in batch {self.batch_index}"
                )
            if not isinstance(count, Integral) or isinstance(count, bool) or count < 0:
                raise ValueError(
                    f"Expected a nonnegative integer token count for {name!r} in batch {self.batch_index}"
                )
            if count:
                counts[name] = int(count)
        total = sum(counts.values())
        if total != self.tokens_per_batch:
            raise ValueError(
                f"Batch {self.batch_index} allocated {total} targets, expected {self.tokens_per_batch}"
            )
        return counts


class ValidationBatchIterator(Iterator[tuple[str, PackedBatch]]):
    """Read one source to completion before advancing to the next source."""

    def __init__(
        self, readers: Mapping[str, SampleReader], *, tokens_per_batch: int
    ) -> None:
        """Keep the readers in source order without requesting any documents."""
        self.remaining_sources = deque(readers.items())
        self.tokens_per_batch = tokens_per_batch

    def __next__(self) -> tuple[str, PackedBatch]:
        """Keep samples whole and return the final partial batch of each source."""
        while self.remaining_sources:
            source, reader = self.remaining_sources[0]
            samples = reader.read_samples(self.tokens_per_batch, split_to_fit=False)
            if samples:
                return source, build_next_token_batch({source: samples})
            self.remaining_sources.popleft()
        raise StopIteration
