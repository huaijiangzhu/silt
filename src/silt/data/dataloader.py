"""Assemble training and validation iterators over the same Lance dataset version."""

from collections.abc import Iterator, Sequence
from pathlib import Path
from types import TracebackType
from typing import Self

import lance

from silt.config import TrainingConfig
from silt.data.batch_iterators import (
    SampleTokenBudget,
    TrainingBatchIterator,
    ValidationBatchIterator,
)
from silt.data.batch_prefetch import BatchPrefetcher
from silt.data.packing import PackedBatch, SampleReader
from silt.data.parallel_tokenization import TokenizationPool
from silt.data.sampler import TokenBudgetSampler, derive_source_seed, shuffle_rows
from silt.data.splits import DocumentSplits, load_document_splits
from silt.tokenizers import Tokenizer, load_tokenizer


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
        self._prefetcher = BatchPrefetcher(depth=config.prefetch_depth)
        self._tokenization_pool = TokenizationPool(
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
        # A producer can still be waiting for its last tokenization task.
        self._prefetcher.close()
        self._tokenization_pool.close()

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
            documents = self._tokenization_pool.encode_documents(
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
        return self._prefetcher.start(training_batches)

    def validation_batches(self) -> Iterator[tuple[str, PackedBatch]]:
        """Read each validation source in snapshot order with a fresh cursor."""
        readers = {}
        for name, rows in self.splits.validation.items():
            documents = self._tokenization_pool.encode_documents(
                map(int, rows), source_size=len(rows)
            )
            readers[name] = SampleReader(
                documents, max_targets_per_sample=self.config.model.context_length
            )
        validation_batches = ValidationBatchIterator(
            readers=readers, tokens_per_batch=self.config.tokens_per_batch
        )
        return self._prefetcher.start(validation_batches)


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
