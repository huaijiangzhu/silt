"""Full attention for packed training and batched generation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

from silt.config import ModelConfig
from silt.data import SequencePacking

if TYPE_CHECKING:
    from silt.models.rotary_position_embedding import RotaryPositionEmbedding


class FullAttention(nn.Module):
    """Attend within a single sample, causally for next-token models."""

    def __init__(self, config: ModelConfig, *, causal: bool) -> None:
        """Project queries, keys and values together, then mix the heads."""
        super().__init__()
        width = config.n_embd
        self.causal = causal
        self.num_heads = config.n_head
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryPositionEmbedding,
        packing: SequencePacking | None = None,
    ) -> torch.Tensor:
        """Apply attention within each row or packed segment."""
        qkv = self.qkv(x).view(*x.shape[:-1], 3, self.num_heads, -1)
        projections = rope.rotate_queries_and_keys(qkv)
        if packing is None:
            attended = self._attend_to_sequences(projections)
        else:
            attended = self._attend_to_packed_sequences(projections, packing)
        return self.drop(self.proj(attended.flatten(-2)))

    def _attend_to_sequences(self, projections: torch.Tensor) -> torch.Tensor:
        """Attend to one sequence or a batch of equal-length sequences."""
        # [..., positions, 3, heads, width] -> [..., heads, 3, positions, width]
        query, key, value = projections.transpose(-4, -2).unbind(-3)
        attended = F.scaled_dot_product_attention(
            query, key, value, is_causal=self.causal
        )
        return attended.transpose(-3, -2)

    def _attend_to_packed_sequences(
        self, projections: torch.Tensor, packing: SequencePacking
    ) -> torch.Tensor:
        """Keep samples isolated within a flat stream of variable-length sequences."""
        if projections.is_cuda:
            from torch.nn.attention.varlen import varlen_attn

            query, key, value = projections.unbind(-3)
            return varlen_attn(
                query,
                key,
                value,
                cu_seq_q=packing.cu_seqlens,
                cu_seq_k=packing.cu_seqlens,
                max_q=packing.max_seqlen,
                max_k=packing.max_seqlen,
                window_size=(-1, 0) if self.causal else (-1, -1),
            )

        lengths = packing.cu_seqlens.diff().tolist()
        sequences = projections.split(lengths)
        return torch.cat(
            [self._attend_to_sequences(sequence) for sequence in sequences]
        )
