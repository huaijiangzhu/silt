"""Build FlexAttention masks for packed training and validation.

Each callback returns the boolean entry mask[query_index, key_index] for
two positions in the packed stream. True lets the query attend to the key.
FlexAttention supplies batch and head indices even though we pack all
samples into one stream and share the mask across heads.
"""

import torch
from torch.nn.attention.flex_attention import BlockMask, create_block_mask

from silt.data.packing import PackedBatch

compiled_create_block_mask = torch.compile(
    create_block_mask, dynamic=True, fullgraph=True
)


def build_next_token_positions_and_attention_mask(
    batch: PackedBatch,
) -> tuple[torch.Tensor, BlockMask]:
    """Restart positions at each sample and restrict each query to its own prefix."""
    length = batch.input_ids.numel()
    offsets = batch.sample_offsets
    # Giving the output size keeps repeat_interleave from reading a CUDA scalar.
    sample_starts = offsets[:-1].repeat_interleave(offsets.diff(), output_size=length)
    positions_in_sample = torch.arange(length, device=offsets.device) - sample_starts

    def compute_attention_mask_entry(
        _batch_index: torch.Tensor,
        _head_index: torch.Tensor,
        query_index: torch.Tensor,
        key_index: torch.Tensor,
    ) -> torch.Tensor:
        sample_start = sample_starts[query_index]
        return (sample_start <= key_index) & (key_index <= query_index)

    attention_mask = compiled_create_block_mask(
        compute_attention_mask_entry,
        B=1,
        H=1,
        Q_LEN=length,
        KV_LEN=length,
        device=offsets.device,
    )
    return positions_in_sample, attention_mask


def build_block_denoising_attention_mask(visible_ranges: torch.Tensor) -> BlockMask:
    """Allow the clean prefix and the query block, including all visible peers."""
    prefix_start, prefix_end, block_start, block_end = visible_ranges.unbind()

    def compute_attention_mask_entry(
        _batch_index: torch.Tensor,
        _head_index: torch.Tensor,
        query_index: torch.Tensor,
        key_index: torch.Tensor,
    ) -> torch.Tensor:
        in_clean_prefix = (prefix_start[query_index] <= key_index) & (
            key_index < prefix_end[query_index]
        )
        in_current_block = (block_start[query_index] <= key_index) & (
            key_index < block_end[query_index]
        )
        return in_clean_prefix | in_current_block

    length = visible_ranges.size(1)
    return compiled_create_block_mask(
        compute_attention_mask_entry,
        B=1,
        H=1,
        Q_LEN=length,
        KV_LEN=length,
        device=visible_ranges.device,
    )
