"""Choose sampling, packing and noise policies for one training run."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import chain
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from silt.config import MixedBlockDiffusionConfig, TrainingConfig
from silt.data import ModelBatch
from silt.data.collator import (
    build_next_token_batch,
    build_next_token_batches_by_source,
)
from silt.data.dataset import DocumentDataset, GroupStream
from silt.data.diffusion import build_denoising_batch
from silt.data.packing import PackedBatch, SourceGroup, pack_sequences
from silt.data.sampler import read_sources_in_order, sample_mixture
from silt.data.splits import load_document_splits
from silt.tokenizers import Tokenizer, load_tokenizer


@dataclass(frozen=True)
class TrainingData:
    """Keep the fixed vocabulary, loaders and split metadata together."""

    tokenizer: Tokenizer
    training_loader: DataLoader[ModelBatch]
    validation_loader: DataLoader[list[tuple[str, PackedBatch]]]
    document_counts: dict[str, int]
    version: int

    def validation_batches(self) -> Iterator[tuple[str, PackedBatch]]:
        """Expose one source per batch, including partial source tails."""
        return chain.from_iterable(self.validation_loader)


def create_dataloader[T](
    stream: GroupStream,
    *,
    collate_fn: Callable[[list[SourceGroup]], T],
    worker_seed: int,
    groups_per_batch: int,
    prefetch_depth: int,
    persistent: bool,
) -> DataLoader[T]:
    """Give one worker ownership of the ordered stream without advancing the model RNG."""
    prefetch = prefetch_depth > 0
    return DataLoader(
        stream,
        batch_size=groups_per_batch,
        collate_fn=collate_fn,
        num_workers=int(prefetch),
        prefetch_factor=prefetch_depth or None,
        multiprocessing_context="spawn" if prefetch else None,
        persistent_workers=persistent and prefetch,
        generator=torch.Generator().manual_seed(worker_seed),
    )


def load_training_data(
    path: str | Path,
    *,
    source: str | Sequence[str],
    version: int | None,
    config: TrainingConfig,
) -> TrainingData:
    """Share one loading path while choosing different policies for the splits."""
    tokenizer = load_tokenizer(config.tokenizer / "tokenizer.json")
    splits, version = load_document_splits(
        path, source=source, version=version, config=config.split
    )

    def documents_by_source(
        texts_by_source: dict[str, list[str]],
    ) -> dict[str, DocumentDataset]:
        """Share the tokenizer across all local document collections."""
        return {
            name: DocumentDataset(texts, tokenizer)
            for name, texts in texts_by_source.items()
        }

    model = config.model
    groups_per_batch = config.tokens_per_batch // model.context_length
    make_loader = partial(
        create_dataloader,
        groups_per_batch=groups_per_batch,
        prefetch_depth=config.prefetch_depth,
        worker_seed=config.seeds.data_loader,
    )
    training = GroupStream(
        partial(
            sample_mixture,
            documents_by_source(splits.training),
            pack=partial(
                pack_sequences,
                context_length=model.context_length,
                max_targets_per_sample=model.max_targets_per_sample,
                split_to_fit=True,
            ),
            weights=config.token_mixture,
            frequency_exponent=config.frequency_exponent,
            source_selection_seed=config.seeds.source_selection,
            document_order_seed=config.seeds.document_order,
            num_groups=config.training_steps * groups_per_batch,
        )
    )
    training_collator: Callable[[list[SourceGroup]], ModelBatch] = (
        build_next_token_batch
    )
    if isinstance(model, MixedBlockDiffusionConfig):
        training_collator = partial(
            build_denoising_batch,
            mask_id=tokenizer.vocab_size,
            block_sizes=model.training_block_sizes,
            rng=torch.Generator().manual_seed(config.seeds.diffusion_noise),
        )

    # Both objectives predict the next token at every position during validation.
    validation = GroupStream(
        partial(
            read_sources_in_order,
            documents_by_source(splits.validation),
            pack=partial(
                pack_sequences,
                context_length=model.context_length,
                max_targets_per_sample=model.context_length,
                split_to_fit=False,
            ),
        )
    )
    return TrainingData(
        tokenizer=tokenizer,
        training_loader=make_loader(
            training, collate_fn=training_collator, persistent=False
        ),
        validation_loader=make_loader(
            validation, collate_fn=build_next_token_batches_by_source, persistent=True
        ),
        document_counts={
            "train": sum(map(len, splits.training.values())),
            "val": sum(map(len, splits.validation.values())),
        },
        version=version,
    )
