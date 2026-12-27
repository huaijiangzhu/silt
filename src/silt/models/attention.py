"""Full attention for packed training and batched generation."""

import torch
from torch import nn
from torch.nn import functional as F

from silt.config import AutoregressiveConfig, ModelSettings
from silt.data import SequencePacking
from silt.models.rotary_position_embedding import apply_rope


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
        packing: SequencePacking | None = None,
    ) -> torch.Tensor:
        """Apply attention within each row or packed segment."""
        qkv = self.qkv(x).view(*x.shape[:-1], 3, self.num_heads, -1)
        query, key, value = qkv.unbind(-3)
        query = apply_rope(query, rotations)
        key = apply_rope(key, rotations)
        if packing is None:
            attended = self._apply_batched_attention(query, key, value)
        else:
            attended = self._apply_packed_attention(query, key, value, packing)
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

    def _apply_packed_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        packing: SequencePacking,
    ) -> torch.Tensor:
        """Apply CUDA varlen attention to [tokens, heads, channels] projections."""
        if not query.is_cuda:
            raise RuntimeError(
                "Packed attention requires CUDA. Use batched inputs for CPU generation."
            )

        from torch.nn.attention.varlen import varlen_attn

        packed = packing.pack_key_values(key, value)
        return varlen_attn(
            query,
            packed.key,
            packed.value,
            cu_seq_q=packing.cu_seqlens,
            cu_seq_k=packed.offsets,
            max_q=packing.max_seqlen,
            max_k=packed.max_length,
            window_size=(-1, 0) if self.causal else (-1, -1),
        )
