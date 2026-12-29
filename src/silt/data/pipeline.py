"""Choose sampling, packing and noise policies for one training run."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property, partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from silt.config import (
    DuplicateDownsamplingConfig,
    MixedBlockDiffusionConfig,
    TrainingConfig,
)
from silt.data import ModelBatch
from silt.data.collator import build_next_token_batch
from silt.data.dataset import PackedDataset, SampleReader
from silt.data.diffusion import build_denoising_batch
from silt.data.packing import PackedBatch
from silt.data.sampler import (
    ShuffledSampler,
    TokenBudgetSampler,
    derive_source_seed,
    downsample_duplicates,
)
from silt.data.splits import DocumentSplits, load_document_splits
from silt.tokenizers import Tokenizer, load_tokenizer


def read_training_batches(
    readers: Mapping[str, SampleReader], *, config: TrainingConfig, mask_id: int
) -> Iterator[ModelBatch]:
    """Allocate the full target budget before fetching any samples or applying noise."""
    sampler = TokenBudgetSampler(
        {name: config.token_mixture.get(name, 1.0) for name in readers},
        tokens_per_batch=config.tokens_per_batch,
        seed=config.seeds.source_selection,
    )
    for batch_index in range(config.training_steps):
        token_budget_by_source = sampler.sample(batch_index)
        samples_by_source = {
            name: readers[name].read_samples(budget, split_to_fit=True)
            for name, budget in token_budget_by_source.items()
            if budget
        }
        batch = build_next_token_batch(samples_by_source)
        if isinstance(config.model, MixedBlockDiffusionConfig):
            yield build_denoising_batch(
                batch,
                batch_index=batch_index,
                mask_id=mask_id,
                block_sizes=config.model.training_block_sizes,
                seed=config.seeds.diffusion_noise,
            )
        else:
            yield batch


def read_validation_batches(
    readers: Mapping[str, SampleReader], *, tokens_per_batch: int
) -> Iterator[PackedBatch]:
    """Score each source in order without cutting samples at batch boundaries."""
    for name, reader in readers.items():
        while samples := reader.read_samples(tokens_per_batch, split_to_fit=False):
            yield build_next_token_batch({name: samples})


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
    def training_dataset(self) -> PackedDataset[ModelBatch]:
        """Prepare each source's static sampling policy once per snapshot."""
        config = self.config
        sources = {}
        selection = config.document_selection
        for name, texts in self.splits.training.items():
            policy = selection.by_source.get(name, selection.default)
            seed = derive_source_seed(config.seeds.document_order, name)
            select_indices = None
            if isinstance(policy, DuplicateDownsamplingConfig):
                select_indices = downsample_duplicates(texts, policy.exponent)
            sources[name] = texts, ShuffledSampler(len(texts), seed, select_indices)

        return PackedDataset(
            sources=sources,
            tokenizer=self.tokenizer,
            max_targets_per_sample=config.model.max_targets_per_sample,
            read_batches=partial(
                read_training_batches, config=config, mask_id=self.tokenizer.vocab_size
            ),
        )

    def training_batches(self) -> Iterator[ModelBatch]:
        """Create an independent iterator with position-based selection and noise."""
        return iter(self.create_dataloader(self.training_dataset))

    def validation_batches(self) -> Iterator[tuple[str, PackedBatch]]:
        """Score each source separately, including the final partial batch."""
        for batch in self.validation_loader:
            (source,) = batch.tokens_by_source
            yield source, batch

    @cached_property
    def validation_loader(self) -> DataLoader[PackedBatch]:
        """Reuse the worker across evaluations. Both objectives score clean targets."""
        dataset = PackedDataset(
            sources={
                name: (texts, range(len(texts)))
                for name, texts in self.splits.validation.items()
            },
            tokenizer=self.tokenizer,
            max_targets_per_sample=self.config.model.context_length,
            read_batches=partial(
                read_validation_batches, tokens_per_batch=self.config.tokens_per_batch
            ),
        )
        return self.create_dataloader(dataset, persistent=True)

    def create_dataloader[T](
        self, dataset: PackedDataset[T], *, persistent: bool = False
    ) -> DataLoader[T]:
        """Prefetch complete token-budgeted batches without advancing the model RNG."""
        depth = self.config.prefetch_depth
        return DataLoader(
            dataset,
            batch_size=None,
            num_workers=int(depth > 0),
            prefetch_factor=depth or None,
            multiprocessing_context="spawn" if depth else None,
            persistent_workers=persistent and depth > 0,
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
