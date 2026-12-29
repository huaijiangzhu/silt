"""Choose sampling, packing and noise policies for one training run."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cached_property, partial
from itertools import chain
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from silt.config import (
    DuplicateDownsamplingConfig,
    MixedBlockDiffusionConfig,
    TrainingConfig,
)
from silt.data import ModelBatch
from silt.data.collator import (
    build_next_token_batch,
    build_next_token_batches_by_source,
)
from silt.data.dataset import PackedDataset, concatenate_sources, mix_sources
from silt.data.diffusion import build_denoising_batch
from silt.data.packing import PackedBatch, SourceGroup
from silt.data.sampler import ShuffledSampler, derive_source_seed, downsample_duplicates
from silt.data.splits import DocumentSplits, load_document_splits
from silt.tokenizers import Tokenizer, load_tokenizer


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
    def training_dataset(self) -> PackedDataset:
        """Prepare each source's static sampling policy once per snapshot."""
        config = self.config
        model = config.model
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
            combine_sources=partial(
                mix_sources,
                token_mixture=config.token_mixture,
                seed=config.seeds.source_selection,
                num_groups=config.training_steps * self.groups_per_batch,
            ),
            tokenizer=self.tokenizer,
            context_length=model.context_length,
            max_targets_per_sample=model.max_targets_per_sample,
            split_to_fit=True,
        )

    def training_batches(self) -> Iterator[ModelBatch]:
        """Create an independent iterator with position-based selection and noise."""
        model = self.config.model
        collate: Callable[[list[SourceGroup]], ModelBatch] = build_next_token_batch
        if isinstance(model, MixedBlockDiffusionConfig):
            collate = partial(
                build_denoising_batch,
                mask_id=self.tokenizer.vocab_size,
                block_sizes=model.training_block_sizes,
                seed=self.config.seeds.diffusion_noise,
            )
        return iter(self.create_dataloader(self.training_dataset, collate))

    def validation_batches(self) -> Iterator[tuple[str, PackedBatch]]:
        """Score each source separately, including the final partial batch."""
        return chain.from_iterable(self.validation_loader)

    @cached_property
    def validation_loader(self) -> DataLoader[list[tuple[str, PackedBatch]]]:
        """Reuse the worker across evaluations. Both objectives score clean targets."""
        context_length = self.config.model.context_length
        dataset = PackedDataset(
            sources={
                name: (texts, range(len(texts)))
                for name, texts in self.splits.validation.items()
            },
            combine_sources=concatenate_sources,
            tokenizer=self.tokenizer,
            context_length=context_length,
            max_targets_per_sample=context_length,
            split_to_fit=False,
        )
        return self.create_dataloader(
            dataset, build_next_token_batches_by_source, persistent=True
        )

    @property
    def groups_per_batch(self) -> int:
        """Each full group supplies one context of targets."""
        return self.config.tokens_per_batch // self.config.model.context_length

    def create_dataloader[T](
        self,
        dataset: PackedDataset,
        collate_fn: Callable[[list[SourceGroup]], T],
        *,
        persistent: bool = False,
    ) -> DataLoader[T]:
        """Give one worker the ordered stream without advancing the model RNG."""
        depth = self.config.prefetch_depth
        return DataLoader(
            dataset,
            batch_size=self.groups_per_batch,
            collate_fn=collate_fn,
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
