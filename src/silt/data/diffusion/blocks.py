"""Pack clean prefixes and independently corrupted blocks for a single forward."""

from dataclasses import dataclass
from typing import Self

import torch

from silt.data.collator import (
    PackedBatch,
    cumulative_offsets,
    expand_ranges,
)


@dataclass(frozen=True)
class BlockPacking:
    """RoPE positions and the two key ranges visible to each query token."""

    position_ids: torch.Tensor
    visible_ranges: torch.Tensor

    @classmethod
    def from_clean_prefixes(
        cls,
        *,
        query_lengths: torch.Tensor,
        prefix_starts: torch.Tensor,
        prefix_lengths: torch.Tensor,
    ) -> Self:
        """Share a clean prefix across each block without copying its keys or values.

        For [BOS, A, B, A′, B′, C′], B′ sees [BOS, A] and [B′].
        Both B and B′ start at the same RoPE position, just after [BOS, A].
        """
        offsets = cumulative_offsets(query_lengths)
        ranges = torch.stack(
            (
                prefix_starts,
                prefix_starts + prefix_lengths,
                offsets[:-1],
                offsets[1:],
            )
        )
        return cls(
            position_ids=expand_ranges(prefix_lengths, query_lengths),
            visible_ranges=ranges.int().repeat_interleave(query_lengths, dim=1),
        )

    def allows_attention(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        """Allow earlier clean blocks and the entire query block, including itself."""
        prefix_start, prefix_end, block_start, block_end = self.visible_ranges.unbind()
        in_prefix = (prefix_start[query] <= key) & (key < prefix_end[query])
        in_block = (block_start[query] <= key) & (key < block_end[query])
        return in_prefix | in_block

    def to(self, device: str | torch.device) -> Self:
        """Move the positions and visible ranges once per batch."""
        return type(self)(self.position_ids.to(device), self.visible_ranges.to(device))


@dataclass(frozen=True)
class MixedBlocks:
    """One prediction slot per original target, including the shifted AR slots."""

    input_ids: torch.Tensor
    packing: BlockPacking
    target_slots: torch.Tensor
    diffusion_lengths: torch.Tensor
    autoregressive: torch.Tensor


def sample_block_sizes(
    count: int, choices: tuple[int, ...], rng: torch.Generator
) -> torch.Tensor:
    """Choose independently per sample, without consulting the sequence lengths."""
    return torch.tensor(choices)[torch.randint(len(choices), (count,), generator=rng)]


def _pack_attention(
    counts: torch.Tensor, widths: torch.Tensor, sample_starts: torch.Tensor
) -> BlockPacking:
    """Describe each query by the length of the clean context it can see.

    Three targets at width 1 use [BOS], [a], [b], with prefix lengths 0, 1, 2.
    Three blocks at width 4 use [BOS], A, B, A′, B′, C′, with lengths
    0, 1, 5, 1, 5, 9. A carry token takes the place of BOS on continuations.
    """
    query_counts = torch.where(widths == 1, counts, 2 * counts)
    first_query = query_counts.cumsum(0) - query_counts
    sample = torch.arange(len(counts)).repeat_interleave(query_counts)
    ordinal = torch.arange(len(sample)) - first_query[sample]
    width = widths[sample]

    # The conditioning token is the first clean query, outside block zero.
    first_noisy = counts[sample]
    block_index = torch.where(ordinal < first_noisy, ordinal - 1, ordinal - first_noisy)
    return BlockPacking.from_clean_prefixes(
        query_lengths=torch.where(ordinal == 0, 1, width),
        prefix_starts=sample_starts[sample],
        prefix_lengths=(1 + block_index * width).clamp_min(0),
    )


def pack_mixed_blocks(
    batch: PackedBatch, widths: torch.Tensor, mask_id: int
) -> MixedBlocks:
    """Keep the BOS or boundary input and pad only the last noisy block."""
    lengths = batch.packing.sample_offsets.diff()
    counts = (lengths + widths - 1) // widths
    # Store one conditioning token and every clean block with a successor.
    # At width one this is exactly the original shifted input sequence.
    clean_lengths = 1 + (counts - 1) * widths
    noisy_lengths = torch.where(widths == 1, 0, counts * widths)
    input_lengths = clean_lengths + noisy_lengths
    starts = input_lengths.cumsum(0) - input_lengths
    packing = _pack_attention(counts, widths, starts)

    # Copy clean inputs only. The masking step will reveal unmasked targets
    # in the noisy stream, leaving unused tail positions masked.
    input_ids = batch.input_ids.new_full(packing.position_ids.shape, mask_id)
    clean_slots = expand_ranges(starts, clean_lengths)
    source_slots = expand_ranges(batch.packing.sample_offsets[:-1], clean_lengths)
    input_ids[clean_slots] = batch.input_ids[source_slots]

    # AR predicts from the clean stream. Diffusion predicts from the noisy
    # stream that follows it. Each original target has exactly one slot.
    is_ar = widths == 1
    prediction_starts = torch.where(is_ar, starts, starts + clean_lengths)
    target_slots = expand_ranges(prediction_starts, lengths)
    target_lengths = widths.repeat_interleave(counts)
    target_lengths[counts.cumsum(0) - 1] = lengths - (counts - 1) * widths
    return MixedBlocks(
        input_ids=input_ids,
        packing=packing,
        target_slots=target_slots,
        diffusion_lengths=target_lengths[~is_ar.repeat_interleave(counts)],
        autoregressive=is_ar.repeat_interleave(lengths),
    )
