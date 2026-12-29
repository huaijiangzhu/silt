"""Build the tokenizer and data loaders for one training run."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from silt.config import TrainingConfig
from silt.data.collator import PackedBatch
from silt.data.dataloader import create_dataloader, create_validation_dataloader
from silt.data.dataset import DocumentDataset
from silt.data.documents import load_documents
from silt.data.packing import pack_sequences
from silt.data.sampler import keep_probabilities, mix_datasets, sample_documents
from silt.data.splits import split_documents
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
    rows, version = load_documents(path, source=source, version=version)
    splits = split_documents(rows, config.split)
    del rows
    training = splits.training
    validation = splits.validation
    train_texts = [text for texts in training.values() for text in texts]
    tokenizer = fit_tokenizer(config.tokenizer, train_texts)
    max_targets = config.model.max_targets_per_sample
    # Source draws, per-source document order and diffusion noise use separate RNGs.
    streams = {}
    for index, name in enumerate(sorted(training)):
        texts = training[name]
        documents = sample_documents(
            DocumentDataset(texts, tokenizer),
            probabilities=keep_probabilities(texts, config.frequency_exponent),
            rng=torch.Generator().manual_seed(config.seed + 4 + index),
        )
        streams[name] = pack_sequences(
            documents,
            context_length=config.model.context_length,
            max_targets_per_sample=max_targets,
        )
    mixture = mix_datasets(
        streams,
        weights=config.token_mixture,
        rng=torch.Generator().manual_seed(config.seed + 1),
    )
    training_batches = create_dataloader(
        mixture, tokens_per_batch=config.tokens_per_batch
    )
    validation_loaders = {
        name: create_validation_dataloader(
            DocumentDataset(texts, tokenizer),
            max_targets_per_sample=max_targets,
            tokens_per_batch=config.tokens_per_batch,
        )
        for name, texts in validation.items()
    }
    return TrainingData(
        tokenizer=tokenizer,
        training_batches=training_batches,
        validation_loaders=validation_loaders,
        document_counts={
            "train": len(train_texts),
            "val": sum(map(len, validation.values())),
        },
        version=version,
    )
