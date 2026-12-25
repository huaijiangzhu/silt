"""Shift and pack independent samples for causal attention."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SequencePacking:
    """Positions and boundaries for a flat stream of independent sequences."""

    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int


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
            SequencePacking(
                self.packing.position_ids.to(device),
                self.packing.cu_seqlens.to(device),
                self.packing.max_seqlen,
            ),
        )

    def prefix(self, tokens: int) -> "PackedBatch":
        """Trim the final CPU batch to the exact remaining training budget."""
        if tokens < 1:
            raise ValueError("Expected a positive token budget")
        if tokens >= self.input_ids.numel():
            return self
        boundaries = self.packing.cu_seqlens
        ends = boundaries[boundaries < tokens]
        offsets = torch.cat([ends, ends.new_tensor([tokens])])
        return PackedBatch(
            self.input_ids[:tokens],
            self.target_ids[:tokens],
            SequencePacking(
                self.packing.position_ids[:tokens], offsets, int(offsets.diff().max())
            ),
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
