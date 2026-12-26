"""Shift and pack independent samples for causal attention."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SequencePacking:
    """Positions and boundaries for a flat stream of independent sequences."""

    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int

    def to(self, device: str | torch.device) -> "SequencePacking":
        """Move position and offset tensors together."""
        return SequencePacking(
            self.position_ids.to(device), self.cu_seqlens.to(device), self.max_seqlen
        )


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
    offsets = torch.zeros(len(samples) + 1, dtype=torch.int32)
    torch.cumsum(lengths, dim=0, out=offsets[1:])
    positions = torch.arange(int(offsets[-1])) - offsets[:-1].repeat_interleave(lengths)
    return PackedBatch(
        torch.cat([s[:-1] for s in samples]),
        torch.cat([s[1:] for s in samples]),
        SequencePacking(positions, offsets, int(lengths.max())),
    )
