"""Prepare RoPE once per batch and reuse it in every attention layer."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class RotaryEmbedding:
    """Rotations for the current batch, independent of the attention layout."""

    _coefficients: torch.Tensor

    def rotate_queries_and_keys(self, qkv: torch.Tensor) -> torch.Tensor:
        """Rotate adjacent Q/K channels in [..., sequence, 3, heads, width], preserving V."""
        cos, sin = self._coefficients.unbind(-1)
        query_key, value = qkv.split((2, 1), dim=-3)
        even, odd = query_key.unflatten(-1, (-1, 2)).unbind(-1)
        rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1)
        return torch.cat((rotated.flatten(-2).to(value.dtype), value), dim=-3)


class RotaryEmbeddingCache(nn.Module):
    """Precompute rotations for all supported positions without checkpoint weights."""

    def __init__(self, head_dim: int, context_length: int, *, theta: float) -> None:
        """Assign one rotation frequency to each pair of channels."""
        super().__init__()
        channels = torch.arange(0, head_dim, 2, dtype=torch.float32)
        frequencies = theta ** (-channels / head_dim)
        angles = torch.outer(torch.arange(context_length), frequencies)
        # Gather both coefficients together and broadcast across Q/K and heads.
        table = torch.stack((angles.cos(), angles.sin()), dim=-1)
        self._table = nn.Buffer(table[:, None, None, :, :], persistent=False)

    def forward(self, position_ids: torch.Tensor) -> RotaryEmbedding:
        """Select rotations using sample-local position IDs."""
        return RotaryEmbedding(self._table[position_ids])
