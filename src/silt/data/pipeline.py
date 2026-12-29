"""Load the tokenizer and build data loaders for one training run."""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from silt.config import MixedBlockDiffusionConfig, ModelConfig, TrainingConfig
from silt.data.collator import PackedBatch
from silt.data.dataloader import ValidationDataLoader, create_dataloader
from silt.data.dataset import DocumentDataset
from silt.data.diffusion import DenoisingBatch, prepare_denoising_batch
from silt.data.packing import pack_sequences
from silt.data.sampler import keep_probabilities, mix_datasets, sample_documents
from silt.data.splits import load_document_splits
from silt.tokenizers import Tokenizer, load_tokenizer

type ModelBatch = PackedBatch | DenoisingBatch


def prepare_model_batches(
    batches: Iterable[PackedBatch],
    config: ModelConfig,
    *,
    vocab_size: int,
    rng: torch.Generator,
    training: bool,
) -> Iterator[ModelBatch]:
    """Finish CPU preparation as the producer advances the packed stream."""
    if isinstance(config, MixedBlockDiffusionConfig):
        # The mask is an input-only token immediately after the vocabulary.
        for batch in batches:
            yield prepare_denoising_batch(
                config, batch, vocab_size, rng, training=training
            )
    else:
        yield from batches


@dataclass(frozen=True)
class TrainingData:
    """Keep the fixed vocabulary, batches and split metadata together."""

    tokenizer: Tokenizer
    model_config: ModelConfig
    training_batches: Iterator[ModelBatch]
    validation_loaders: dict[str, ValidationDataLoader]
    document_counts: dict[str, int]
    version: int

    def validation_batches(self) -> Iterator[tuple[str, Iterator[ModelBatch]]]:
        """Replay one noise stream across all sources on every validation pass."""
        rng = torch.Generator().manual_seed(0)
        for name, loader in self.validation_loaders.items():
            yield (
                name,
                prepare_model_batches(
                    loader,
                    self.model_config,
                    vocab_size=self.tokenizer.vocab_size,
                    rng=rng,
                    training=False,
                ),
            )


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
    training = splits.training
    validation = splits.validation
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
    packed = create_dataloader(mixture, tokens_per_batch=config.tokens_per_batch)
    validation_loaders = {
        name: ValidationDataLoader(
            DocumentDataset(texts, tokenizer),
            max_targets_per_sample=max_targets,
            tokens_per_batch=config.tokens_per_batch,
        )
        for name, texts in validation.items()
    }
    return TrainingData(
        tokenizer=tokenizer,
        model_config=config.model,
        training_batches=prepare_model_batches(
            packed,
            config.model,
            vocab_size=tokenizer.vocab_size,
            rng=torch.Generator().manual_seed(config.seed + 3),
            training=True,
        ),
        validation_loaders=validation_loaders,
        document_counts={
            "train": sum(map(len, training.values())),
            "val": sum(map(len, validation.values())),
        },
        version=version,
    )
