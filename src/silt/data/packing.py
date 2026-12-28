"""Split selected documents into bounded next-token samples."""

from collections.abc import Iterable

import torch


def split_into_samples(
    documents: Iterable[torch.Tensor], max_targets_per_sample: int
) -> list[torch.Tensor]:
    """Share a boundary token so every target, including EOS, occurs once."""
    if max_targets_per_sample < 1:
        raise ValueError("max_targets_per_sample must be positive")
    samples = []
    for tokens in documents:
        if len(tokens) - 1 <= max_targets_per_sample:
            samples.append(tokens)
            continue
        for start in range(0, len(tokens) - 1, max_targets_per_sample):
            samples.append(tokens[start : start + max_targets_per_sample + 1])
    return samples
