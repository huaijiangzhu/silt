"""Choose sampling, packing and noise policies for one training run."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import chain
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from silt.config import MixedBlockDiffusionConfig, TrainingConfig
from silt.data.collator import BatchCollator, ModelBatch
from silt.data.dataset import DocumentDataset, GroupStream
from silt.data.packing import pack_sequences
from silt.data.sampler import read_sources_in_order, sample_mixture
from silt.data.splits import load_document_splits
from silt.tokenizers import Tokenizer, load_tokenizer


@dataclass(frozen=True)
class TrainingData:
    """Keep the fixed vocabulary, loaders and split metadata together."""

    tokenizer: Tokenizer
    training_loader: DataLoader[ModelBatch]
    validation_loader: DataLoader[list[tuple[str, ModelBatch]]]
    document_counts: dict[str, int]
    version: int

    def validation_batches(self) -> Iterator[tuple[str, ModelBatch]]:
        """Expose one source per batch, including partial source tails."""
        return chain.from_iterable(self.validation_loader)


def create_dataloader[T](
    stream: GroupStream[T],
    *,
    groups_per_batch: int,
    prefetch_depth: int,
    persistent: bool,
) -> DataLoader[T]:
    """Give one worker ownership of the ordered stream and its collation RNG."""
    prefetch = prefetch_depth > 0
    return DataLoader(
        stream,
        batch_size=groups_per_batch,
        collate_fn=stream.collate,
        num_workers=int(prefetch),
        prefetch_factor=prefetch_depth or None,
        multiprocessing_context="spawn" if prefetch else None,
        persistent_workers=persistent and prefetch,
        generator=torch.Generator().manual_seed(stream.seed),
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
    pack = partial(
        pack_sequences,
        context_length=model.context_length,
        max_targets_per_sample=model.max_targets_per_sample,
    )
    make_loader = partial(
        create_dataloader,
        groups_per_batch=groups_per_batch,
        prefetch_depth=config.prefetch_depth,
    )
    if isinstance(model, MixedBlockDiffusionConfig):
        training_widths = model.training_block_sizes
        validation_width = model.tokens_per_block
    else:
        training_widths = validation_width = None

    training = GroupStream(
        iter_groups=partial(
            sample_mixture,
            documents_by_source(splits.training),
            pack=partial(pack, split_to_fit=True),
            weights=config.token_mixture,
            frequency_exponent=config.frequency_exponent,
            seed=config.seed,
            num_groups=config.training_steps * groups_per_batch,
        ),
        collator=BatchCollator(
            mask_id=tokenizer.vocab_size, block_sizes=training_widths
        ),
        seed=config.seed + 3,
    )
    validation = GroupStream(
        iter_groups=partial(
            read_sources_in_order,
            documents_by_source(splits.validation),
            pack=partial(pack, split_to_fit=False),
        ),
        collator=BatchCollator(
            mask_id=tokenizer.vocab_size, block_sizes=validation_width
        ).by_source,
        seed=0,
    )
    return TrainingData(
        tokenizer=tokenizer,
        training_loader=make_loader(training, persistent=False),
        validation_loader=make_loader(validation, persistent=True),
        document_counts={
            "train": sum(map(len, splits.training.values())),
            "val": sum(map(len, splits.validation.values())),
        },
        version=version,
    )
