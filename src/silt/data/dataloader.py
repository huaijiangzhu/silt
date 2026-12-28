"""Build fixed-budget training batches and finite validation loaders."""

from collections import Counter
from collections.abc import Iterable, Iterator

import torch
from torch.utils.data import DataLoader

from silt.data.collator import PackedBatch, collate_packed_batch
from silt.data.packing import split_into_samples


def create_dataloader(
    mixture: Iterable[tuple[str, list[torch.Tensor]]],
    *,
    tokens_per_batch: int,
) -> Iterator[PackedBatch]:
    """Flatten whole sequence draws without joining neighboring contexts."""
    samples = []
    counts: Counter[str] = Counter()
    total = 0
    sequence_length = None
    for source, sequence in mixture:
        targets = sum(segment.numel() - 1 for segment in sequence)
        if sequence_length is None:
            sequence_length = targets
            if targets <= 0 or tokens_per_batch <= 0 or tokens_per_batch % targets:
                raise ValueError("Sequences must fit the batch budget exactly")
        elif targets != sequence_length:
            raise ValueError("Every source must supply equal-length sequences")
        samples.extend(sequence)
        counts[source] += targets
        total += targets
        if total == tokens_per_batch:
            yield collate_packed_batch(samples, tokens_by_source=dict(counts))
            samples = []
            counts.clear()
            total = 0
    if samples:
        raise ValueError("Training stream ended with an incomplete batch")


def create_validation_dataloader(
    documents: Iterable[torch.Tensor],
    *,
    max_targets_per_sample: int,
    tokens_per_batch: int,
) -> DataLoader[PackedBatch]:
    """Greedily group whole validation samples once in snapshot order."""
    if tokens_per_batch < max_targets_per_sample:
        raise ValueError("Validation samples must fit the batch budget")
    samples = split_into_samples(documents, max_targets_per_sample)
    groups = []
    start = count = 0
    for i, sample in enumerate(samples):
        targets = len(sample) - 1
        if count + targets > tokens_per_batch:
            groups.append(range(start, i))
            start = i
            count = 0
        count += targets
    if count:
        groups.append(range(start, len(samples)))
    return DataLoader(
        samples,
        batch_sampler=groups,
        collate_fn=collate_packed_batch,
        generator=torch.Generator(),
    )
