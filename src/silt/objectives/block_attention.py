"""Pack clean prefixes and independently corrupted blocks for a single forward."""

from dataclasses import dataclass

import torch

from silt.data.packing import PackedBatch

# An input-only placeholder outside every tokenizer's nonnegative vocabulary.
# MaskedBlockDenoising substitutes its own embedding before the Transformer.
MASK_ID = -1


def cumulative_offsets(lengths: torch.Tensor) -> torch.Tensor:
    """Return the start of each segment followed by the total length."""
    return torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))


def expand_ranges(starts: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Concatenate arange(start, start + length) for each segment."""
    offsets = cumulative_offsets(lengths)
    positions = torch.arange(int(offsets[-1]))
    return positions + (starts - offsets[:-1]).repeat_interleave(lengths)


@dataclass(frozen=True)
class MixedBlocks:
    """Map each original target to the packed input index that predicts it."""

    input_ids: torch.Tensor
    rope_positions: torch.Tensor
    visible_ranges: torch.Tensor
    target_to_input_index: torch.Tensor
    diffusion_lengths: torch.Tensor
    autoregressive: torch.Tensor


def sample_block_sizes(
    count: int, choices: tuple[int, ...], rng: torch.Generator
) -> torch.Tensor:
    """Choose independently per sample, without consulting the sequence lengths."""
    return torch.tensor(choices)[torch.randint(len(choices), (count,), generator=rng)]


def _block_positions_and_ranges(
    clean_counts: torch.Tensor,
    noisy_counts: torch.Tensor,
    widths: torch.Tensor,
    sample_starts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Restart block numbering for the noisy copy of each sample.

    With two clean blocks and three noisy blocks, [A, B, A′, B′, C′]
    have prefix lengths [0, w, 0, w, 2w]. AR has only clean blocks.
    """
    sample = torch.arange(len(widths)).repeat_interleave(clean_counts + noisy_counts)
    stream_lengths = torch.stack((clean_counts, noisy_counts), dim=1).flatten()
    block_index = expand_ranges(torch.zeros_like(stream_lengths), stream_lengths)
    block_lengths = widths[sample]
    prefix_lengths = block_index * block_lengths
    rope_positions = expand_ranges(prefix_lengths, block_lengths)

    # A query can see its clean prefix and its own block. For example,
    # B′ sees [A, B′] even though the packed order is [A, B, A′, B′, C′].
    prefix_starts = sample_starts[sample]
    offsets = cumulative_offsets(block_lengths)
    ranges = torch.stack(
        (prefix_starts, prefix_starts + prefix_lengths, offsets[:-1], offsets[1:])
    )
    return rope_positions, ranges.int().repeat_interleave(block_lengths, dim=1)


def pack_mixed_blocks(batch: PackedBatch, widths: torch.Tensor) -> MixedBlocks:
    """Pack full clean prefixes and noisy blocks with BOS inside block zero.

    For width four, [BOS, a, b, c, d, EOS] becomes
    [BOS, a, b, c] [BOS, M, M, M] [M, M, M, M]. The final two slots
    have no target. A continuation uses its carry token in place of BOS.
    """
    lengths = batch.sample_offsets.diff()
    is_ar = widths == 1
    # Each full block of shifted inputs is a prefix for a later prediction.
    # At width one these inputs already predict every target.
    clean_counts = lengths // widths
    noisy_counts = torch.where(is_ar, 0, clean_counts + 1)
    input_lengths = (clean_counts + noisy_counts) * widths
    starts = cumulative_offsets(input_lengths)[:-1]
    rope_positions, visible_ranges = _block_positions_and_ranges(
        clean_counts, noisy_counts, widths, starts
    )

    input_ids = batch.input_ids.new_full(rope_positions.shape, MASK_ID)
    source_starts = batch.sample_offsets[:-1]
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
        rope_positions=rope_positions,
        visible_ranges=visible_ranges,
        target_to_input_index=expand_ranges(prediction_starts, lengths),
        diffusion_lengths=diffusion_lengths,
        autoregressive=is_ar.repeat_interleave(lengths),
    )
