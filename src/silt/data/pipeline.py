"""Choose sampling and packing policies for one pinned training run."""

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from types import TracebackType
from typing import Self

import lance

from silt.config import TrainingConfig
from silt.data.documents import read_texts
from silt.data.packing import PackedBatch, SampleReader, build_next_token_batch
from silt.data.prefetch import BatchPrefetcher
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
    ) -> None:
        """Keep row indices and a fixed tokenizer. Each pass owns its cursors."""
        self.snapshot = snapshot
        self.version = snapshot.version
        self.tokenizer = tokenizer
        self.splits = splits
        self.config = config.model_copy(deep=True)
        self.prefetcher = (
            BatchPrefetcher(
                snapshot,
                tokenizer,
                workers=config.tokenization_workers,
                documents_per_task=config.documents_per_tokenization_batch,
                depth=config.prefetch_depth,
            )
            if config.prefetch_depth
            else None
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
        if self.prefetcher:
            self.prefetcher.close()

    @property
    def document_counts(self) -> dict[str, int]:
        """Count original rows before sampling or packing."""
        return {
            "train": sum(map(len, self.splits.training.values())),
            "val": sum(map(len, self.splits.validation.values())),
        }

    def _read_documents(
        self, rows: Iterable[int], *, source_size: int
    ) -> Iterator[list[int]]:
        """Read in draw order with one bounded tokenization buffer for this source."""
        if self.prefetcher is None:
            for row in rows:
                text = read_texts(self.snapshot, [row])[0].as_py()
                yield self.tokenizer.encode(text)
            return
        yield from self.prefetcher.encode_documents(rows, source_size=source_size)

    def __iter__(self) -> Iterator[PackedBatch]:
        """Begin an independent training pass at batch zero."""
        batches = self._training_batches()
        return self.prefetcher.batches(batches) if self.prefetcher else batches

    def _training_batches(self) -> Iterator[PackedBatch]:
        """Fill each source budget exactly, retaining any unfinished document."""
        config = self.config
        sources = self.splits.training
        sampler = TokenBudgetSampler(
            {name: config.token_mixture.get(name, 1.0) for name in sources},
            tokens_per_batch=config.tokens_per_batch,
            seed=config.seeds.source_selection,
        )
        readers = {}
        for name, rows in sources.items():
            seed = derive_source_seed(config.seeds.document_order, name)
            documents = self._read_documents(
                shuffle_rows(rows, seed=seed),
                source_size=len(rows),
            )
            readers[name] = SampleReader(
                documents, max_targets_per_sample=config.max_targets_per_sample
            )

        for batch_index in range(config.training_steps):
            token_budget_by_source = sampler.sample(batch_index)
            samples_by_source = {
                name: readers[name].read_samples(budget, split_to_fit=True)
                for name, budget in token_budget_by_source.items()
                if budget
            }
            yield build_next_token_batch(samples_by_source)

    def validation_batches(self) -> Iterator[tuple[str, PackedBatch]]:
        """Run a fresh finite pass without advancing the training readers."""
        batches = self._validation_batches()
        return self.prefetcher.batches(batches) if self.prefetcher else batches

    def _validation_batches(self) -> Iterator[tuple[str, PackedBatch]]:
        """Keep whole samples per source, including the final partial batch."""
        for name, rows in self.splits.validation.items():
            documents = self._read_documents(map(int, rows), source_size=len(rows))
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
) -> DataLoader:
    """Pin both the tokenizer and the snapshot before constructing any iterators."""
    tokenizer = load_tokenizer(config.tokenizer / "tokenizer.json")
    snapshot = lance.dataset(str(path), version=version)
    splits = load_document_splits(snapshot, source=source, config=config.split)
    return DataLoader(snapshot, tokenizer, splits, config)
