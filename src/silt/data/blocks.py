"""Pack clean prefixes and independently corrupted blocks for a single forward."""

from dataclasses import dataclass
from typing import Self

import torch

from silt.data.collator import SequencePacking


@dataclass(frozen=True)
class BlockPacking(SequencePacking):
    """Each query block sees its own keys plus the preceding clean blocks."""

    key_indices: torch.Tensor
    key_offsets: torch.Tensor
    max_key_length: int

    def to(self, device: str | torch.device) -> Self:
        """Move the shared attention layout once per batch."""
        return type(self)(
            self.position_ids.to(device),
            self.cu_seqlens.to(device),
            self.max_seqlen,
            self.key_indices.to(device),
            self.key_offsets.to(device),
            self.max_key_length,
        )


@dataclass(frozen=True)
class BlockBatch:
    """Real targets mapped to full-width blocks, with reusable clean context."""

    clean_blocks: torch.Tensor
    has_successor: torch.Tensor
    packing: BlockPacking


def pack_blocks(
    target_ids: torch.Tensor, packing: SequencePacking, width: int, mask_id: int
) -> BlockBatch:
    """Round each sample up independently. Never expose padding or add EOS targets.

    For a sample A B C, store noisy A' B' C' and clean A B. The last clean
    block has no successors. All samples' noisy blocks precede all clean ones.
    """
    counts = (packing.cu_seqlens.diff().long() + width - 1) // width
    starts = counts.cumsum(0) - counts
    sample = torch.arange(len(counts)).repeat_interleave(counts)
    block = torch.arange(len(sample)) - starts[sample]
    has_successor = block + 1 < counts[sample]
    offsets_in_block = packing.position_ids % width
    target_blocks = (offsets_in_block == 0).long().cumsum(0) - 1
    target_slots = target_blocks * width + offsets_in_block
    clean = target_ids.new_full((len(block), width), mask_id)
    clean.view(-1)[target_slots] = target_ids

    # Block numbers restart in each sample and are identical in both streams.
    ordinal = torch.cat([block, block[has_successor]])
    columns = torch.arange(width)
    positions = (ordinal[:, None] * width + columns).flatten()
    query_offsets = torch.arange(len(ordinal) + 1, dtype=torch.int32) * width
    key_counts = ordinal + 1
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), key_counts.cumsum(0)])
    query = torch.arange(len(ordinal)).repeat_interleave(key_counts)
    relative = torch.arange(len(query)) - offsets[query]
    # Each earlier sample omitted one clean block. Only the current block
    # points back into its own stream, so noisy B' can see A and B', never B.
    first_clean = len(block) + starts - torch.arange(len(counts))
    owner = torch.cat([sample, sample[has_successor]])
    keys = torch.where(
        relative == ordinal[query], query, first_clean[owner[query]] + relative
    )
    layout = BlockPacking(
        positions,
        query_offsets,
        width,
        (keys[:, None] * width + columns).flatten(),
        (offsets * width).int(),
        int(counts.max()) * width,
    )
    return BlockBatch(clean, has_successor, layout)
