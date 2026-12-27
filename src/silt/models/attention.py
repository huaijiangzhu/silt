"""Full attention for packed training and batched generation."""

from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F

from silt.config import ModelConfig
from silt.data import SequencePacking
from silt.models.rotary_position_embedding import apply_rope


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
        rotations: torch.Tensor,
        packing: SequencePacking | None = None,
    ) -> torch.Tensor:
        """Apply attention within each row or packed segment."""
        qkv = self.qkv(x).view(*x.shape[:-1], 3, self.num_heads, -1)
        query, key, value = qkv.unbind(-3)
        query = apply_rope(query, rotations)
        key = apply_rope(key, rotations)
        if packing is None:
            attended = self._attend_to_sequences(query, key, value)
        else:
            attended = self._attend_to_packed_sequences(query, key, value, packing)
        return self.drop(self.proj(attended.flatten(-2)))

    def _attend_to_sequences(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        """Attend to one sequence or a batch of equal-length sequences."""
        attended = F.scaled_dot_product_attention(
            query.transpose(-3, -2),
            key.transpose(-3, -2),
            value.transpose(-3, -2),
            is_causal=self.causal,
        )
        return attended.transpose(-3, -2)

    def _attend_to_packed_sequences(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        packing: SequencePacking,
    ) -> torch.Tensor:
        """Keep samples isolated within a flat stream of variable-length sequences."""
        if query.is_cuda:
            from torch.nn.attention.varlen import varlen_attn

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

        return torch.cat(
            [
                self._attend_to_sequences(
                    query[start:end], key[start:end], value[start:end]
                )
                for start, end in pairwise(packing.cu_seqlens.tolist())
            ]
        )
