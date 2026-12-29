"""Load the tokenizer and build data loaders for one training run."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from silt.config import TrainingConfig
from silt.data.collator import ModelBatch, TrainingCollator
from silt.data.dataset import TrainingDataset, ValidationDataset
from silt.data.splits import load_document_splits
from silt.tokenizers import Tokenizer, load_tokenizer


@dataclass(frozen=True)
class TrainingData:
    """Keep the fixed vocabulary, loaders and split metadata together."""

    tokenizer: Tokenizer
    training_loader: DataLoader[ModelBatch]
    validation_loader: DataLoader[tuple[str, ModelBatch]]
    document_counts: dict[str, int]
    version: int


def load_training_data(
    path: str | Path,
    *,
    source: str | Sequence[str],
    version: int | None,
    config: TrainingConfig,
) -> TrainingData:
    """Split the snapshot and prepare loaders without encoding any documents."""
    tokenizer = load_tokenizer(config.tokenizer / "tokenizer.json")
    splits, version = load_document_splits(
        path, source=source, version=version, config=config.split
    )
    groups_per_batch = config.tokens_per_batch // config.model.context_length
    training = TrainingDataset(
        texts_by_source=splits.training,
        tokenizer=tokenizer,
        context_length=config.model.context_length,
        max_targets_per_sample=config.model.max_targets_per_sample,
        token_mixture=config.token_mixture,
        frequency_exponent=config.frequency_exponent,
        seed=config.seed,
        num_groups=config.training_steps * groups_per_batch,
    )
    validation = ValidationDataset(
        texts_by_source=splits.validation,
        tokenizer=tokenizer,
        model=config.model,
        tokens_per_batch=config.tokens_per_batch,
    )
    # Each ordered stream has one owner. Spawn avoids forking a CUDA process.
    prefetch = config.prefetch_depth > 0
    worker_options = {}
    if prefetch:
        worker_options = {
            "num_workers": 1,
            "prefetch_factor": config.prefetch_depth,
            "multiprocessing_context": "spawn",
        }
    training_loader = DataLoader(
        training,
        batch_size=groups_per_batch,
        collate_fn=TrainingCollator(
            config.model, tokenizer.vocab_size, config.seed + 3
        ),
        generator=torch.Generator().manual_seed(config.seed),
        **worker_options,
    )
    validation_loader = DataLoader(
        validation,
        batch_size=None,
        persistent_workers=prefetch,
        generator=torch.Generator().manual_seed(0),
        **worker_options,
    )
    return TrainingData(
        tokenizer=tokenizer,
        training_loader=training_loader,
        validation_loader=validation_loader,
        document_counts={
            "train": sum(map(len, splits.training.values())),
            "val": sum(map(len, splits.validation.values())),
        },
        version=version,
    )
