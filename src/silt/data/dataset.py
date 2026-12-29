"""Tokenize documents lazily and stream training groups or validation batches."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import islice

import torch
from torch.utils.data import Dataset, IterableDataset

from silt.config import MixedBlockDiffusionConfig, ModelConfig
from silt.data.collator import ModelBatch, SourceGroup, collate_packed_batch
from silt.data.diffusion import prepare_denoising_batch
from silt.data.packing import PackedBatch, pack_sequences, split_into_samples
from silt.data.sampler import keep_probabilities, mix_datasets, sample_documents
from silt.tokenizers import Tokenizer


class DocumentDataset(Dataset[torch.Tensor]):
    """Keep raw texts in source order and encode only the requested rows."""

    def __init__(self, documents: Sequence[str], tokenizer: Tokenizer) -> None:
        """Share the split's texts without copying them or building a token cache."""
        self._documents = documents
        self._tokenizer = tokenizer

    def __len__(self) -> int:
        """Count documents before sampling or splitting."""
        return len(self._documents)

    def __getitem__(self, index: int) -> torch.Tensor:
        """Encode a complete document including BOS and EOS before any cuts."""
        ids = self._tokenizer.encode(self._documents[index])
        return torch.tensor(ids, dtype=torch.long)


@dataclass
class TrainingDataset(IterableDataset[SourceGroup]):
    """Yield one source and exactly context_length targets per item."""

    texts_by_source: dict[str, list[str]]
    tokenizer: Tokenizer
    context_length: int
    max_targets_per_sample: int
    token_mixture: dict[str, float]
    frequency_exponent: float
    seed: int
    num_groups: int

    def __iter__(self) -> Iterator[SourceGroup]:
        """Create independent sampling streams inside the sole loading worker."""
        streams = {}
        for index, name in enumerate(sorted(self.texts_by_source)):
            texts = self.texts_by_source[name]
            documents = sample_documents(
                DocumentDataset(texts, self.tokenizer),
                probabilities=keep_probabilities(texts, self.frequency_exponent),
                rng=torch.Generator().manual_seed(self.seed + 4 + index),
            )
            streams[name] = pack_sequences(
                documents,
                context_length=self.context_length,
                max_targets_per_sample=self.max_targets_per_sample,
            )
        mixture = mix_datasets(
            streams,
            weights=self.token_mixture,
            rng=torch.Generator().manual_seed(self.seed + 1),
        )
        yield from islice(mixture, self.num_groups)


def batch_validation_samples(
    documents: DocumentDataset, *, max_targets_per_sample: int, tokens_per_batch: int
) -> Iterator[PackedBatch]:
    """Greedily group complete validation samples and keep the partial tail."""
    if not 0 < max_targets_per_sample <= tokens_per_batch:
        raise ValueError("Validation samples must fit the batch budget")
    samples = []
    remaining = tokens_per_batch
    for sample in split_into_samples(documents, max_targets_per_sample):
        targets = len(sample) - 1
        if targets > remaining:
            yield collate_packed_batch(samples)
            samples = []
            remaining = tokens_per_batch
        samples.append(sample)
        remaining -= targets
        if remaining == 0:
            yield collate_packed_batch(samples)
            samples = []
            remaining = tokens_per_batch
    if samples:
        yield collate_packed_batch(samples)


@dataclass
class ValidationDataset(IterableDataset[tuple[str, ModelBatch]]):
    """Yield variable-sized batches in source order without mixing source tails."""

    texts_by_source: dict[str, list[str]]
    tokenizer: Tokenizer
    model: ModelConfig
    tokens_per_batch: int

    def __iter__(self) -> Iterator[tuple[str, ModelBatch]]:
        """Replay the same noise across all sources on each validation pass."""
        rng = torch.Generator().manual_seed(0)
        for source, texts in self.texts_by_source.items():
            batches = batch_validation_samples(
                DocumentDataset(texts, self.tokenizer),
                max_targets_per_sample=self.model.max_targets_per_sample,
                tokens_per_batch=self.tokens_per_batch,
            )
            for batch in batches:
                if isinstance(self.model, MixedBlockDiffusionConfig):
                    batch = prepare_denoising_batch(
                        self.model,
                        batch,
                        self.tokenizer.vocab_size,
                        rng,
                        training=False,
                    )
                yield source, batch
