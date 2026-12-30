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
    positions_in_sample: torch.Tensor
    visible_ranges: torch.Tensor
    target_to_input_index: torch.Tensor
    targets_per_denoising_block: torch.Tensor
    autoregressive: torch.Tensor


def sample_block_sizes(
    count: int, choices: tuple[int, ...], rng: torch.Generator
) -> torch.Tensor:
    """Choose independently per sample, without consulting the sequence lengths."""
    return torch.tensor(choices)[torch.randint(len(choices), (count,), generator=rng)]


def compute_block_visibility_ranges(
    positions_in_sample: torch.Tensor,
    sample_starts: torch.Tensor,
    input_lengths: torch.Tensor,
    widths: torch.Tensor,
) -> torch.Tensor:
    """Locate the clean prefix and current block in the packed input.

    In [A, B, A′, B′, C′], B′ sees A and B′. Its position in the
    sample determines how much of the clean prefix it can see.
    Its packed index determines where to find the current block.
    """
    prefix_start = sample_starts.repeat_interleave(input_lengths)
    width = widths.repeat_interleave(input_lengths)
    offset_in_block = positions_in_sample % width
    prefix_end = prefix_start + positions_in_sample - offset_in_block
    packed_indices = torch.arange(len(positions_in_sample))
    block_start = packed_indices - offset_in_block
    return torch.stack(
        (prefix_start, prefix_end, block_start, block_start + width)
    ).int()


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
    clean_lengths = clean_counts * widths
    noisy_lengths = noisy_counts * widths
    input_lengths = clean_lengths + noisy_lengths
    starts = cumulative_offsets(input_lengths)[:-1]

    # Each copy starts at zero. In [A, B, A′, B′, C′], A and A′ occupy
    # different packed indices but share the same positions in the sample.
    copy_lengths = torch.stack((clean_lengths, noisy_lengths), dim=1).flatten()
    positions_in_sample = expand_ranges(torch.zeros_like(copy_lengths), copy_lengths)
    visible_ranges = compute_block_visibility_ranges(
        positions_in_sample, starts, input_lengths, widths
    )

    input_ids = batch.input_ids.new_full(positions_in_sample.shape, MASK_ID)
    source_starts = batch.sample_offsets[:-1]
    input_ids[expand_ranges(starts, clean_lengths)] = batch.input_ids[
        expand_ranges(source_starts, clean_lengths)
    ]

    # The noisy copy needs its own visible BOS. Sharing the clean block's BOS
    # would leak its other tokens through bidirectional attention.
    noisy_starts = starts + clean_lengths
    input_ids[noisy_starts[~is_ar]] = batch.input_ids[source_starts[~is_ar]]
    prediction_starts = torch.where(is_ar, starts, noisy_starts + 1)

    # Remove tail padding first, then exclude BOS even for a one-block sample.
    targets_per_denoising_block = widths.repeat_interleave(noisy_counts)
    offsets = cumulative_offsets(noisy_counts[~is_ar])
    targets_per_denoising_block[offsets[1:] - 1] = 1 + lengths[~is_ar] % widths[~is_ar]
    targets_per_denoising_block[offsets[:-1]] -= 1
    return MixedBlocks(
        input_ids=input_ids,
        positions_in_sample=positions_in_sample,
        visible_ranges=visible_ranges,
        target_to_input_index=expand_ranges(prediction_starts, lengths),
        targets_per_denoising_block=targets_per_denoising_block,
        autoregressive=is_ar.repeat_interleave(lengths),
    )
