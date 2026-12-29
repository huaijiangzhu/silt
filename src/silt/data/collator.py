"""Shift next-token targets and pack variable-length sequences."""

from dataclasses import dataclass, field

import torch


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


def collate_packed_batch(
    samples: list[torch.Tensor], *, tokens_by_source: dict[str, int] | None = None
) -> PackedBatch:
    """Shift inside each sample, then concatenate and restart positions at zero."""
    lengths = torch.tensor([len(s) - 1 for s in samples], dtype=torch.long)
    return PackedBatch(
        torch.cat([s[:-1] for s in samples]),
        torch.cat([s[1:] for s in samples]),
        build_sequence_packing(lengths),
        tokens_by_source or {},
    )
