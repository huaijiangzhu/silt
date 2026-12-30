"""Choose sampling and packing policies for one training run."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from itertools import chain, islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from silt.config import DuplicateDownsamplingConfig, TrainingConfig
from silt.data.dataset import SampleReader, TokenizedDocuments
from silt.data.packing import PackedBatch, build_next_token_batch
from silt.data.sampler import (
    ShuffledSampler,
    TokenBudgetSampler,
    derive_source_seed,
    downsample_duplicates,
)
from silt.data.splits import DocumentSplits, load_document_splits
from silt.tokenizers import Tokenizer, load_tokenizer


def read_training_batches(
    readers: Mapping[str, SampleReader], *, sampler: TokenBudgetSampler, steps: int
) -> Iterator[PackedBatch]:
    """Fill each budget with clean, independently shifted input and target pairs."""
    for batch_index in range(steps):
        token_budget_by_source = sampler.sample(batch_index)
        samples_by_source = {
            name: readers[name].read_samples(budget, split_to_fit=True)
            for name, budget in token_budget_by_source.items()
            if budget
        }
        yield build_next_token_batch(samples_by_source)


@dataclass(frozen=True)
class TrainingData:
    """Keep the snapshot and the recipe for each pass, without training cursors."""

    tokenizer: Tokenizer
    splits: DocumentSplits = field(repr=False)
    version: int
    config: TrainingConfig

    @property
    def document_counts(self) -> dict[str, int]:
        """Count original rows before sampling or packing."""
        return {
            "train": sum(map(len, self.splits.training.values())),
            "val": sum(map(len, self.splits.validation.values())),
        }

    @cached_property
    def document_samplers(self) -> dict[str, ShuffledSampler]:
        """Compute duplicate retention probabilities once per training source."""
        samplers = {}
        selection = self.config.document_selection
        for name, texts in self.splits.training.items():
            policy = selection.by_source.get(name, selection.default)
            seed = derive_source_seed(self.config.seeds.document_order, name)
            select_indices = None
            if isinstance(policy, DuplicateDownsamplingConfig):
                select_indices = downsample_duplicates(texts, policy.exponent)
            samplers[name] = ShuffledSampler(len(texts), seed, select_indices)
        return samplers

    def training_batches(self) -> Iterator[PackedBatch]:
        """Give each source a fresh ordered reader and divide the worker budget once."""
        config = self.config
        sources = self.splits.training
        sampler = TokenBudgetSampler(
            {name: config.token_mixture.get(name, 1.0) for name in sources},
            tokens_per_batch=config.tokens_per_batch,
            seed=config.seeds.source_selection,
        )
        workers, extra = divmod(config.tokenization_workers, len(sources))
        readers = {}
        for i, (name, texts) in enumerate(sources.items()):
            documents = map(texts.__getitem__, self.document_samplers[name])
            loader = self.create_tokenization_loader(
                documents,
                workers=workers + int(i < extra),
                batch_size=min(len(texts), config.documents_per_tokenization_batch),
            )
            readers[name] = SampleReader(
                chain.from_iterable(loader),
                max_targets_per_sample=config.max_targets_per_sample,
            )
        yield from read_training_batches(
            readers, sampler=sampler, steps=config.training_steps
        )

    @cached_property
    def validation_loader(self) -> DataLoader[list[list[int]]]:
        """Reuse one ordered worker across all sources and evaluation passes."""
        documents = list(chain.from_iterable(self.splits.validation.values()))
        return self.create_tokenization_loader(
            documents,
            workers=1,
            batch_size=self.config.documents_per_tokenization_batch,
            persistent=True,
        )

    def validation_batches(self) -> Iterator[tuple[str, PackedBatch]]:
        """Keep each source's final partial batch and never split a sample to fill it."""
        documents = chain.from_iterable(self.validation_loader)
        for name, texts in self.splits.validation.items():
            reader = SampleReader(
                islice(documents, len(texts)),
                max_targets_per_sample=self.config.model.context_length,
            )
            while samples := reader.read_samples(
                self.config.tokens_per_batch, split_to_fit=False
            ):
                yield name, build_next_token_batch({name: samples})

    def create_tokenization_loader(
        self,
        documents: Iterable[str],
        *,
        workers: int,
        batch_size: int,
        persistent: bool = False,
    ) -> DataLoader[list[list[int]]]:
        """Dispatch raw texts in order. Preserve variable-length ID lists for packing."""
        depth = self.config.prefetch_depth
        workers = workers if depth else 0
        return DataLoader(
            TokenizedDocuments(self.tokenizer),
            sampler=documents,
            batch_size=batch_size if workers else 1,
            collate_fn=list,
            num_workers=workers,
            prefetch_factor=depth if workers else None,
            multiprocessing_context="spawn" if workers else None,
            persistent_workers=persistent and workers > 0,
            generator=torch.Generator().manual_seed(self.config.seeds.data_loader),
        )


def load_training_data(
    path: str | Path,
    *,
    source: str | Sequence[str],
    version: int | None,
    config: TrainingConfig,
) -> TrainingData:
    """Pin the tokenizer, snapshot and settings before constructing any iterators."""
    tokenizer = load_tokenizer(config.tokenizer / "tokenizer.json")
    splits, version = load_document_splits(
        path, source=source, version=version, config=config.split
    )
    return TrainingData(tokenizer, splits, version, config.model_copy(deep=True))
