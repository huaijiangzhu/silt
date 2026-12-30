"""Full attention for packed training and batched generation."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from silt.config import ModelConfig
from silt.models.rotary_position_embedding import apply_rope

type AttentionMask = torch.Tensor | BlockMask

compiled_flex_attention = torch.compile(flex_attention, dynamic=True, fullgraph=True)


class FullAttention(nn.Module):
    """Apply the supplied visibility mask to all attention heads."""

    def __init__(self, config: ModelConfig) -> None:
        """Project queries, keys and values together, then mix the heads."""
        super().__init__()
        width = config.n_embd
        self.num_heads = config.n_head
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rotations: torch.Tensor,
        attention_mask: AttentionMask,
    ) -> torch.Tensor:
        """Apply attention within each row or packed segment."""
        qkv = self.qkv(x).view(*x.shape[:-1], 3, self.num_heads, -1)
        query, key, value = qkv.unbind(-3)
        query = apply_rope(query, rotations)
        key = apply_rope(key, rotations)
        if isinstance(attention_mask, BlockMask):
            attended = self._apply_packed_attention(query, key, value, attention_mask)
        else:
            attended = self._apply_batched_attention(query, key, value, attention_mask)
        return self.drop(self.proj(attended.flatten(-2)))

    @staticmethod
    def _apply_batched_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply SDPA to [batch, sequence, heads, channels] projections."""
        attended = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=attention_mask,
        )
        return attended.transpose(1, 2)

    @staticmethod
    def _apply_packed_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: BlockMask,
    ) -> torch.Tensor:
        """Run FlexAttention on one packed stream in [batch, heads, tokens, channels] order."""
        q, k, v = (x.transpose(0, 1).unsqueeze(0) for x in (query, key, value))
        attended = compiled_flex_attention(q, k, v, block_mask=attention_mask)
        return attended.squeeze(0).transpose(0, 1)
