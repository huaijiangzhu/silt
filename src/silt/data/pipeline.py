"""Build the tokenizer and data loaders for one training run."""

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from silt.config import TrainingConfig
from silt.data.collator import PackedBatch
from silt.data.dataloader import create_dataloader, iter_training_batches
from silt.data.dataset import DocumentDataset
from silt.data.documents import load_source_documents, split_documents
from silt.data.packing import split_into_samples
from silt.data.sampler import keep_probabilities
from silt.tokenizers import Tokenizer, fit_tokenizer


@dataclass(frozen=True)
class TrainingData:
    """Keep the fitted vocabulary, batches and split metadata together."""

    tokenizer: Tokenizer
    training_batches: Iterator[PackedBatch]
    validation_loaders: dict[str, DataLoader[PackedBatch]]
    document_counts: dict[str, int]
    version: int


def load_training_data(
    path: str | Path,
    *,
    source: str | Sequence[str],
    version: int | None,
    config: TrainingConfig,
) -> TrainingData:
    """Split one snapshot and fit BPE before any training documents are sampled."""
    rows, version = load_source_documents(path, source=source, version=version)
    train_texts, val_texts = split_documents(
        [text for _, text in rows],
        validation_fraction=config.validation_fraction,
        rng=torch.Generator().manual_seed(config.seed),
    )
    held_out = set(val_texts)
    validation = defaultdict(list)
    for source_name, text in rows:
        if text in held_out:
            validation[source_name].append(text)

    probabilities = None
    if config.frequency_exponent or config.source_weights:
        probabilities = keep_probabilities(
            [row for row in rows if row[1] not in held_out],
            config.frequency_exponent,
            config.source_weights,
        )

    tokenizer = fit_tokenizer(config.tokenizer, train_texts)
    max_targets = config.model.max_targets_per_sample
    training_batches = iter_training_batches(
        DocumentDataset(train_texts, tokenizer),
        max_targets_per_sample=max_targets,
        tokens_per_batch=config.tokens_per_batch,
        probabilities=probabilities,
        shuffle_rng=torch.Generator().manual_seed(config.seed + 1),
        sampling_rng=torch.Generator().manual_seed(config.seed + 2),
    )
    validation_loaders = {
        name: create_dataloader(
            split_into_samples(DocumentDataset(texts, tokenizer), max_targets),
            config.tokens_per_batch,
        )
        for name, texts in validation.items()
    }
    return TrainingData(
        tokenizer=tokenizer,
        training_batches=training_batches,
        validation_loaders=validation_loaders,
        document_counts={"train": len(train_texts), "val": len(val_texts)},
        version=version,
    )
