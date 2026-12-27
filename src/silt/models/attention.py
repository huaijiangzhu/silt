"""Full attention for packed training and batched generation."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import (
    BlockMask,
    create_block_mask,
    flex_attention,
)

from silt.config import AutoregressiveConfig, ModelSettings
from silt.data import SequencePacking
from silt.data.diffusion import BlockPacking
from silt.models.rotary_position_embedding import apply_rope

compiled_create_block_mask = torch.compile(
    create_block_mask, dynamic=True, fullgraph=True
)
compiled_flex_attention = torch.compile(flex_attention, dynamic=True, fullgraph=True)


def build_packed_attention_mask(packing: SequencePacking | BlockPacking) -> BlockMask:
    """Build one mask shared by all attention heads and Transformer layers."""

    def visible(
        batch: torch.Tensor, head: torch.Tensor, query: torch.Tensor, key: torch.Tensor
    ) -> torch.Tensor:
        return packing.allows_attention(query, key)

    length = packing.position_ids.numel()
    return compiled_create_block_mask(
        visible,
        B=1,
        H=1,
        Q_LEN=length,
        KV_LEN=length,
        device=packing.position_ids.device,
    )


class FullAttention(nn.Module):
    """Attend within a single sample, causally for next-token models."""

    def __init__(self, config: ModelSettings) -> None:
        """Project queries, keys and values together, then mix the heads."""
        super().__init__()
        width = config.n_embd
        self.tokens_per_block = (
            1 if isinstance(config, AutoregressiveConfig) else config.tokens_per_block
        )
        self.causal = self.tokens_per_block == 1
        self.num_heads = config.n_head
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rotations: torch.Tensor,
        block_mask: BlockMask | None = None,
    ) -> torch.Tensor:
        """Apply attention within each row or packed segment."""
        qkv = self.qkv(x).view(*x.shape[:-1], 3, self.num_heads, -1)
        query, key, value = qkv.unbind(-3)
        query = apply_rope(query, rotations)
        key = apply_rope(key, rotations)
        if block_mask is None:
            attended = self._apply_batched_attention(query, key, value)
        else:
            attended = self._apply_packed_attention(query, key, value, block_mask)
        return self.drop(self.proj(attended.flatten(-2)))

    def _apply_batched_attention(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        """Apply SDPA to [batch, sequence, heads, channels] projections."""
        allowed = None
        if not self.causal:
            positions = torch.arange(query.size(1), device=query.device)
            # BOS at position zero occupies its own block before block zero.
            blocks = (positions - 1) // self.tokens_per_block
            allowed = blocks[:, None] >= blocks[None, :]
        attended = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=allowed,
            is_causal=self.causal,
        )
        return attended.transpose(1, 2)

    @staticmethod
    def _apply_packed_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        block_mask: BlockMask,
    ) -> torch.Tensor:
        """Run FlexAttention on one packed stream in [batch, heads, tokens, channels] order."""
        q, k, v = (x.transpose(0, 1).unsqueeze(0) for x in (query, key, value))
        attended = compiled_flex_attention(q, k, v, block_mask=block_mask)
        return attended.squeeze(0).transpose(0, 1)
