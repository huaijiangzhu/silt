"""Pack clean prefixes and independently corrupted blocks for a single forward."""

from dataclasses import dataclass
from typing import Self

import torch

from silt.data.packing import (
    PackedBatch,
    cumulative_offsets,
    expand_ranges,
)

# An input-only placeholder outside every tokenizer's nonnegative vocabulary.
# MaskedBlockDenoising substitutes its own embedding before the Transformer.
MASK_ID = -1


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

        For [A, B, A′, B′, C′], B′ sees clean A and noisy B′.
        Both B and B′ start at the same RoPE position, just after A.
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

    def to(self, device: str | torch.device, *, non_blocking: bool = False) -> Self:
        """Move the positions and visible ranges once per batch."""
        return type(self)(
            self.position_ids.to(device, non_blocking=non_blocking),
            self.visible_ranges.to(device, non_blocking=non_blocking),
        )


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
    clean_counts: torch.Tensor,
    noisy_counts: torch.Tensor,
    widths: torch.Tensor,
    sample_starts: torch.Tensor,
) -> BlockPacking:
    """Restart block numbering for the noisy copy of each sample.

    With two clean blocks and three noisy blocks, [A, B, A′, B′, C′]
    have prefix lengths [0, w, 0, w, 2w]. AR has only clean blocks.
    """
    sample = torch.arange(len(widths)).repeat_interleave(clean_counts + noisy_counts)
    stream_lengths = torch.stack((clean_counts, noisy_counts), dim=1).flatten()
    block_index = expand_ranges(torch.zeros_like(stream_lengths), stream_lengths)
    return BlockPacking.from_clean_prefixes(
        query_lengths=widths[sample],
        prefix_starts=sample_starts[sample],
        prefix_lengths=block_index * widths[sample],
    )


def pack_mixed_blocks(batch: PackedBatch, widths: torch.Tensor) -> MixedBlocks:
    """Pack full clean prefixes and noisy blocks with BOS inside block zero.

    For width four, [BOS, a, b, c, d, EOS] becomes
    [BOS, a, b, c] [BOS, M, M, M] [M, M, M, M]. The final two slots
    have no target. A continuation uses its carry token in place of BOS.
    """
    lengths = batch.packing.sample_offsets.diff()
    is_ar = widths == 1
    # Each full block of shifted inputs is a prefix for a later prediction.
    # At width one these inputs already predict every target.
    clean_counts = lengths // widths
    noisy_counts = torch.where(is_ar, 0, clean_counts + 1)
    input_lengths = (clean_counts + noisy_counts) * widths
    starts = cumulative_offsets(input_lengths)[:-1]
    packing = _pack_attention(clean_counts, noisy_counts, widths, starts)

    input_ids = batch.input_ids.new_full(packing.position_ids.shape, MASK_ID)
    source_starts = batch.packing.sample_offsets[:-1]
    clean_lengths = clean_counts * widths
    input_ids[expand_ranges(starts, clean_lengths)] = batch.input_ids[
        expand_ranges(source_starts, clean_lengths)
    ]

    # The noisy copy needs its own visible BOS. Sharing the clean block's BOS
    # would leak its other tokens through bidirectional attention.
    noisy_starts = starts + clean_lengths
    input_ids[noisy_starts[~is_ar]] = batch.input_ids[source_starts[~is_ar]]
    prediction_starts = torch.where(is_ar, starts, noisy_starts + 1)

    # Remove tail padding first, then exclude BOS even for a one-block sample.
    diffusion_lengths = widths.repeat_interleave(noisy_counts)
    offsets = cumulative_offsets(noisy_counts[~is_ar])
    diffusion_lengths[offsets[1:] - 1] = 1 + lengths[~is_ar] % widths[~is_ar]
    diffusion_lengths[offsets[:-1]] -= 1
    return MixedBlocks(
        input_ids=input_ids,
        packing=packing,
        target_slots=expand_ranges(prediction_starts, lengths),
        diffusion_lengths=diffusion_lengths,
        autoregressive=is_ar.repeat_interleave(lengths),
    )
