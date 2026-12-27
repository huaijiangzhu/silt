"""Full attention for packed training and batched generation."""

import torch
from torch import nn
from torch.nn import functional as F

from silt.config import ModelConfig
from silt.data import SequencePacking


class RotaryEmbedding(nn.Module):
    """Cache the sine and cosine tables without adding checkpoint weights."""

    def __init__(self, head_dim: int, context_length: int, *, theta: float) -> None:
        """Compute one frequency for each pair of channels."""
        super().__init__()
        channels = torch.arange(0, head_dim, 2, dtype=torch.float32)
        frequencies = theta ** (-channels / head_dim)
        angles = torch.outer(torch.arange(context_length), frequencies)
        # Broadcast across Q/K and heads, with an optional leading batch axis.
        self.cos = nn.Buffer(angles.cos()[:, None, None, :], persistent=False)
        self.sin = nn.Buffer(angles.sin()[:, None, None, :], persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Look up cosine and sine values for every layer to reuse."""
        return self.cos[position_ids], self.sin[position_ids]


def apply_rotary_embedding(
    projections: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Rotate Q and K in [..., sequence, 3, heads, head_dim], preserving V."""
    query_key, value = projections.split((2, 1), dim=-3)
    even, odd = query_key.unflatten(-1, (-1, 2)).unbind(-1)
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1)
    return torch.cat((rotated.flatten(-2).to(value.dtype), value), dim=-3)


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
        cos: torch.Tensor,
        sin: torch.Tensor,
        packing: SequencePacking | None = None,
    ) -> torch.Tensor:
        """Apply attention within each row or packed segment."""
        projections = self.qkv(x).view(*x.shape[:-1], 3, self.num_heads, -1)
        projections = apply_rotary_embedding(projections, cos, sin)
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
