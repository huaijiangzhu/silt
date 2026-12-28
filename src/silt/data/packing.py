"""Pack target tokens without joining unrelated contexts."""

from collections.abc import Iterable, Iterator

import torch


def pack_sequences(
    documents: Iterable[torch.Tensor],
    *,
    sequence_length: int,
    max_targets_per_sample: int | None = None,
) -> Iterator[list[torch.Tensor]]:
    """Fill a sequence from a continuing stream of tokenized documents.

    Each view contains its conditioning token plus the targets it contributes.
    A cut reuses the last target as the next input. Each view starts a new
    attention segment, including continuations at the next sequence boundary.
    """
    if max_targets_per_sample is None:
        max_targets_per_sample = sequence_length
    if sequence_length < 1 or max_targets_per_sample < 1:
        raise ValueError("Sequence and sample lengths must be positive")
    samples = []
    remaining = sequence_length
    for tokens in documents:
        start = 0
        while start < len(tokens) - 1:
            count = min(len(tokens) - 1 - start, remaining, max_targets_per_sample)
            samples.append(tokens[start : start + count + 1])
            start += count
            remaining -= count
            if remaining == 0:
                yield samples
                samples = []
                remaining = sequence_length
    if samples:
        raise ValueError("Training stream ended with an incomplete sequence")


def split_into_samples(
    documents: Iterable[torch.Tensor], max_targets_per_sample: int
) -> list[torch.Tensor]:
    """Split validation documents at fixed offsets, preserving every tail."""
    if max_targets_per_sample < 1:
        raise ValueError("max_targets_per_sample must be positive")
    return [
        tokens[start : start + max_targets_per_sample + 1]
        for tokens in documents
        for start in range(0, len(tokens) - 1, max_targets_per_sample)
    ]
