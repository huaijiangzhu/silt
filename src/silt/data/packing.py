"""Pack target tokens without joining unrelated contexts."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import torch


def pack_sequences(
    documents: Iterable[torch.Tensor],
    *,
    context_length: int,
    max_targets_per_sample: int | None = None,
) -> Iterator[list[torch.Tensor]]:
    """Yield groups of exactly context_length targets from one source.

    Each view contains its conditioning token plus the targets it contributes.
    A cut reuses the last target as the next input. Each view starts a new
    attention segment, even when a document continues in the next group.
    """
    if max_targets_per_sample is None:
        max_targets_per_sample = context_length
    if context_length < 1 or max_targets_per_sample < 1:
        raise ValueError("Context and sample lengths must be positive")
    samples = []
    remaining = context_length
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
                remaining = context_length
    if samples:
        raise ValueError("Training stream ended with fewer than context_length targets")


def split_into_samples(
    documents: Iterable[torch.Tensor], max_targets_per_sample: int
) -> Iterator[torch.Tensor]:
    """Yield validation samples on demand, preserving every document tail."""
    if max_targets_per_sample < 1:
        raise ValueError("max_targets_per_sample must be positive")
    return (
        tokens[start : start + max_targets_per_sample + 1]
        for tokens in documents
        for start in range(0, len(tokens) - 1, max_targets_per_sample)
    )


def cumulative_offsets(lengths: torch.Tensor) -> torch.Tensor:
    """Return the start of each segment followed by the total length."""
    return torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))


def expand_ranges(starts: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Concatenate arange(start, start + length) for each segment."""
    offsets = cumulative_offsets(lengths)
    positions = torch.arange(int(offsets[-1]))
    return positions + (starts - offsets[:-1]).repeat_interleave(lengths)


@dataclass(frozen=True)
class SequencePacking:
    """Positions and sample boundaries for packed next-token prediction."""

    position_ids: torch.Tensor
    sample_offsets: torch.Tensor

    def allows_attention(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        """Allow keys from the start of this sample through the query itself."""
        sample_start = query - self.position_ids[query]
        return (sample_start <= key) & (key <= query)

    def to(
        self, device: str | torch.device, *, non_blocking: bool = False
    ) -> "SequencePacking":
        """Move the packed layout with its inputs."""
        return SequencePacking(
            self.position_ids.to(device, non_blocking=non_blocking),
            self.sample_offsets.to(device, non_blocking=non_blocking),
        )


def build_sequence_packing(lengths: torch.Tensor) -> SequencePacking:
    """Restart positions at zero in each independent sequence."""
    offsets = cumulative_offsets(lengths)
    positions = torch.arange(int(offsets[-1])) - offsets[:-1].repeat_interleave(lengths)
    return SequencePacking(positions, offsets)


@dataclass(frozen=True)
class PackedBatch:
    """Pair model inputs with next-token targets for the training loop."""

    input_ids: torch.Tensor
    target_ids: torch.Tensor
    packing: SequencePacking
    tokens_by_source: dict[str, int] = field(default_factory=dict)

    @property
    def num_targets(self) -> int:
        """Count original next-token targets, including EOS."""
        return self.target_ids.numel()

    def to(
        self, device: str | torch.device, *, non_blocking: bool = False
    ) -> "PackedBatch":
        """Move the shifted tokens and their layout together."""
        return PackedBatch(
            self.input_ids.to(device, non_blocking=non_blocking),
            self.target_ids.to(device, non_blocking=non_blocking),
            self.packing.to(device, non_blocking=non_blocking),
            self.tokens_by_source,
        )
