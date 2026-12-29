"""Build fixed-budget training batches and finite validation loaders."""

from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, IterableDataset

from silt.data.collator import PackedBatch, collate_packed_batch
from silt.data.dataset import DocumentDataset
from silt.data.packing import split_into_samples


def create_dataloader(
    mixture: Iterable[tuple[str, list[torch.Tensor]]],
    *,
    tokens_per_batch: int,
) -> Iterator[PackedBatch]:
    """Combine groups of samples without changing their attention boundaries."""
    samples = []
    counts: Counter[str] = Counter()
    total = 0
    context_length = None
    for source, group in mixture:
        targets = sum(segment.numel() - 1 for segment in group)
        if context_length is None:
            context_length = targets
            if targets <= 0 or tokens_per_batch <= 0 or tokens_per_batch % targets:
                raise ValueError(
                    "The batch budget must be a positive multiple of context_length"
                )
        elif targets != context_length:
            raise ValueError(
                "Every source must supply the same number of targets per group"
            )
        samples.extend(group)
        counts[source] += targets
        total += targets
        if total == tokens_per_batch:
            yield collate_packed_batch(samples, tokens_by_source=dict(counts))
            samples = []
            counts.clear()
            total = 0
    if samples:
        raise ValueError("Training stream ended with an incomplete batch")


@dataclass
class _ValidationBatches(IterableDataset[list[torch.Tensor]]):
    """Start a fresh, finite pass over the same documents for each evaluation."""

    documents: DocumentDataset
    max_targets_per_sample: int
    tokens_per_batch: int

    def __iter__(self) -> Iterator[list[torch.Tensor]]:
        """Pack complete samples greedily and flush the final partial batch."""
        batch = []
        remaining = self.tokens_per_batch
        for sample in split_into_samples(self.documents, self.max_targets_per_sample):
            targets = len(sample) - 1
            if targets > remaining:
                yield batch
                batch = []
                remaining = self.tokens_per_batch
            batch.append(sample)
            remaining -= targets
            if not remaining:
                yield batch
                batch = []
                remaining = self.tokens_per_batch
        if batch:
            yield batch


def create_validation_dataloader(
    documents: DocumentDataset,
    *,
    max_targets_per_sample: int,
    tokens_per_batch: int,
) -> DataLoader[PackedBatch]:
    """Stream validation in snapshot order without precomputing token lengths."""
    if not 0 < max_targets_per_sample <= tokens_per_batch:
        raise ValueError("Validation samples must fit the batch budget")
    return DataLoader(
        _ValidationBatches(documents, max_targets_per_sample, tokens_per_batch),
        batch_size=None,
        collate_fn=collate_packed_batch,
        generator=torch.Generator(),
    )
