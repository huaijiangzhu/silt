"""Assemble packed batches for a validation pass or successive training epochs."""

from collections.abc import Iterator, Sequence

import torch
from torch.utils.data import DataLoader

from silt.data.collator import PackedBatch, collate_packed_batch
from silt.data.dataset import DocumentDataset
from silt.data.packing import split_into_samples
from silt.data.sampler import TokenBatchSampler, sample_documents


def create_dataloader(
    samples: Sequence[torch.Tensor],
    tokens_per_batch: int,
    *,
    shuffle_rng: torch.Generator | None = None,
) -> DataLoader[PackedBatch]:
    """Use separate generators for sample order and DataLoader worker seeds."""
    return DataLoader(
        samples,
        batch_sampler=TokenBatchSampler(samples, tokens_per_batch, shuffle_rng),
        collate_fn=collate_packed_batch,
        generator=torch.Generator(),
    )


def iter_training_batches(
    documents: DocumentDataset,
    *,
    max_targets_per_sample: int,
    tokens_per_batch: int,
    probabilities: torch.Tensor | None,
    shuffle_rng: torch.Generator,
    sampling_rng: torch.Generator,
) -> Iterator[PackedBatch]:
    """Select whole documents before splitting and shuffling their samples."""
    if not len(documents):
        raise ValueError("Training requires at least one document")
    if probabilities is None:
        samples = split_into_samples(documents, max_targets_per_sample)
        loader = create_dataloader(samples, tokens_per_batch, shuffle_rng=shuffle_rng)
        while True:
            yield from loader

    while True:
        selected = sample_documents(documents, probabilities, sampling_rng)
        samples = split_into_samples(selected, max_targets_per_sample)
        yield from create_dataloader(samples, tokens_per_batch, shuffle_rng=shuffle_rng)
