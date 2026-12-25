"""Assemble the PyTorch loader for packed samples."""

import torch
from torch.utils.data import DataLoader, Dataset

from silt.data.collator import PackedBatch, collate_packed_batch
from silt.data.sampler import TokenBatchSampler


def create_dataloader(
    dataset: Dataset[torch.Tensor],
    tokens_per_batch: int,
    *,
    shuffle_rng: torch.Generator | None = None,
) -> DataLoader[PackedBatch]:
    """Use separate generators for sample order and DataLoader worker seeds."""
    return DataLoader(
        dataset,
        batch_sampler=TokenBatchSampler(dataset, tokens_per_batch, shuffle_rng),
        collate_fn=collate_packed_batch,
        generator=torch.Generator(),
    )
