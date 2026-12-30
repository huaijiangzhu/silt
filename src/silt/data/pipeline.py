"""Choose sampling and packing policies for one pinned training run."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from types import TracebackType
from typing import Self

import lance

from silt.config import TrainingConfig
from silt.data.packing import PackedBatch, SampleReader, build_next_token_batch
from silt.data.prefetch import LoaderWorkers
from silt.data.sampler import TokenBudgetSampler, derive_source_seed, shuffle_rows
from silt.data.splits import DocumentSplits, load_document_splits
from silt.tokenizers import Tokenizer, load_tokenizer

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


class DataLoader:
    """Yield ready-to-train batches and reuse the same workers for validation."""

    def __init__(
        self,
        snapshot: lance.LanceDataset,
        tokenizer: Tokenizer,
        splits: DocumentSplits,
        config: TrainingConfig,
        *,
        sample_token_budget: SampleTokenBudget | None = None,
    ) -> None:
        """Choose the training sampler once, keeping document cursors per pass.

        A custom sampler maps a zero-based batch index to target counts by
        source. Prefetch can request later indices before training consumes them.
        """
        self.version = snapshot.version
        self.tokenizer = tokenizer
        self.splits = splits
        self.config = config.model_copy(deep=True)
        if sample_token_budget is None and splits.training:
            sampler = TokenBudgetSampler(
                {name: config.token_mixture.get(name, 1.0) for name in splits.training},
                tokens_per_batch=config.tokens_per_batch,
                seed=config.seeds.source_selection,
            )
            sample_token_budget = sampler.sample
        self.sample_token_budget = sample_token_budget
        self.workers = LoaderWorkers(
            snapshot,
            tokenizer,
            workers=config.tokenization_workers,
            documents_per_task=config.documents_per_tokenization_batch,
            depth=config.prefetch_depth,
        )

    def __enter__(self) -> Self:
        """Scope the pool to one training run."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release outstanding work on normal exit, cancellation or failure."""
        self.workers.close()

    @property
    def document_counts(self) -> dict[str, int]:
        """Count original rows before sampling or packing."""
        return {
            "train": sum(map(len, self.splits.training.values())),
            "val": sum(map(len, self.splits.validation.values())),
        }

    def __iter__(self) -> Iterator[PackedBatch]:
        """Begin an independent training pass at batch zero."""
        if self.sample_token_budget is None:
            raise ValueError("Training requires a nonempty training split")
        config = self.config
        readers = {}
        for name, rows in self.splits.training.items():
            seed = derive_source_seed(config.seeds.document_order, name)
            documents = self.workers.encode_documents(
                shuffle_rows(rows, seed=seed),
                source_size=len(rows),
            )
            readers[name] = SampleReader(
                documents, max_targets_per_sample=config.max_targets_per_sample
            )

        training_batches = TrainingBatchIterator(
            readers=readers,
            sample_token_budget=self.sample_token_budget,
            tokens_per_batch=config.tokens_per_batch,
            training_steps=config.training_steps,
        )
        return self.workers.prefetch(training_batches)

    def validation_batches(self) -> Iterator[tuple[str, PackedBatch]]:
        """Run a fresh finite pass without advancing the training readers."""
        return self.workers.prefetch(self._validation_batches())

    def _validation_batches(self) -> Iterator[tuple[str, PackedBatch]]:
        """Keep whole samples per source, including the final partial batch."""
        for name, rows in self.splits.validation.items():
            documents = self.workers.encode_documents(
                map(int, rows), source_size=len(rows)
            )
            reader = SampleReader(
                documents, max_targets_per_sample=self.config.model.context_length
            )
            while samples := reader.read_samples(
                self.config.tokens_per_batch, split_to_fit=False
            ):
                yield name, build_next_token_batch({name: samples})


def load_training_data(
    path: str | Path,
    *,
    source: str | Sequence[str],
    version: int | None,
    config: TrainingConfig,
    sample_token_budget: SampleTokenBudget | None = None,
) -> DataLoader:
    """Pin both the tokenizer and the snapshot before constructing any iterators."""
    tokenizer = load_tokenizer(config.tokenizer / "tokenizer.json")
    snapshot = lance.dataset(str(path), version=version)
    splits = load_document_splits(snapshot, source=source, config=config.split)
    return DataLoader(
        snapshot, tokenizer, splits, config, sample_token_budget=sample_token_budget
    )
