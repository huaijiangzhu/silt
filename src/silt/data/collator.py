"""Shift next-token targets and pack variable-length sequences."""

from dataclasses import dataclass

import torch


def cumulative_offsets(lengths: torch.Tensor) -> torch.Tensor:
    """Exclusive segment starts with a final sentinel for varlen attention."""
    return torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))


def expand_ranges(starts: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Concatenate arange(start, start + length) for each segment."""
    offsets = cumulative_offsets(lengths)
    positions = torch.arange(int(offsets[-1]))
    return positions + (starts - offsets[:-1]).repeat_interleave(lengths)


@dataclass(frozen=True)
class PackedKeyValues:
    """Key and value projections aligned with the query segments."""

    key: torch.Tensor
    value: torch.Tensor
    offsets: torch.Tensor
    max_length: int


@dataclass(frozen=True)
class SequencePacking:
    """Positions and boundaries for a flat stream of independent sequences."""

    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int

    def pack_key_values(
        self, key: torch.Tensor, value: torch.Tensor
    ) -> PackedKeyValues:
        """Causal self-attention uses the same spans for queries, keys and values."""
        return PackedKeyValues(key, value, self.cu_seqlens, self.max_seqlen)

    def to(self, device: str | torch.device) -> "SequencePacking":
        """Move position and offset tensors together."""
        return SequencePacking(
            self.position_ids.to(device), self.cu_seqlens.to(device), self.max_seqlen
        )


def pack_sequences(lengths: torch.Tensor) -> SequencePacking:
    """Restart positions at zero in each independent sequence."""
    offsets = cumulative_offsets(lengths)
    positions = torch.arange(int(offsets[-1])) - offsets[:-1].repeat_interleave(lengths)
    return SequencePacking(positions, offsets.int(), int(lengths.max()))


@dataclass(frozen=True)
class PackedBatch:
    """Pair model inputs with next-token targets for the training loop."""

    input_ids: torch.Tensor
    target_ids: torch.Tensor
    packing: SequencePacking

    def to(self, device: str) -> "PackedBatch":
        """Move the tensors together, retaining the host-side maximum."""
        return PackedBatch(
            self.input_ids.to(device),
            self.target_ids.to(device),
            self.packing.to(device),
        )


def collate_packed_batch(samples: list[torch.Tensor]) -> PackedBatch:
    """Shift inside each sample, then concatenate and restart positions at zero."""
    lengths = torch.tensor([len(s) - 1 for s in samples], dtype=torch.int32)
    return PackedBatch(
        torch.cat([s[:-1] for s in samples]),
        torch.cat([s[1:] for s in samples]),
        pack_sequences(lengths),
    )
