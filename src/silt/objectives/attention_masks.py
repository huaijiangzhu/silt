"""Turn the training objective's visibility rules into FlexAttention masks."""

import torch
from torch.nn.attention.flex_attention import BlockMask, create_block_mask

from silt.data.packing import PackedBatch

compiled_create_block_mask = torch.compile(
    create_block_mask, dynamic=True, fullgraph=True
)


def build_causal_attention(batch: PackedBatch) -> tuple[torch.Tensor, BlockMask]:
    """Restart positions at each sample and restrict each query to its own prefix."""
    length = batch.input_ids.numel()
    offsets = batch.sample_offsets
    # Giving the output size keeps repeat_interleave from reading a CUDA scalar.
    sample_starts = offsets[:-1].repeat_interleave(offsets.diff(), output_size=length)
    position_ids = torch.arange(length, device=offsets.device) - sample_starts

    def causal(
        batch_index: torch.Tensor,
        head: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> torch.Tensor:
        return (sample_starts[query] <= key) & (key <= query)

    mask = compiled_create_block_mask(
        causal, B=1, H=1, Q_LEN=length, KV_LEN=length, device=offsets.device
    )
    return position_ids, mask


def build_denoising_attention_mask(visible_ranges: torch.Tensor) -> BlockMask:
    """Allow the clean prefix and the query block, including all visible peers."""
    prefix_start, prefix_end, block_start, block_end = visible_ranges.unbind()

    def visible(
        batch_index: torch.Tensor,
        head: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> torch.Tensor:
        in_prefix = (prefix_start[query] <= key) & (key < prefix_end[query])
        in_block = (block_start[query] <= key) & (key < block_end[query])
        return in_prefix | in_block

    length = visible_ranges.size(1)
    return compiled_create_block_mask(
        visible, B=1, H=1, Q_LEN=length, KV_LEN=length, device=visible_ranges.device
    )
