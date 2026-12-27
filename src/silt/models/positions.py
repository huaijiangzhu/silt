"""Resolve positions once per forward pass and reuse them across attention layers."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from silt.config import ModelConfig, RoPEConfig


@dataclass(frozen=True)
class AbsolutePositions:
    """Learned vectors for the current sequence positions."""

    embeddings: torch.Tensor

    def apply_to_inputs(self, inputs: torch.Tensor) -> torch.Tensor:
        """Add the position vectors before embedding dropout."""
        return inputs + self.embeddings

    def apply_to_qkv(self, projections: torch.Tensor) -> torch.Tensor:
        """The inputs already carry the position vectors."""
        return projections


@dataclass(frozen=True)
class RotaryPositions:
    """Per-position rotations shared by all layers and heads."""

    cos: torch.Tensor
    sin: torch.Tensor

    def apply_to_inputs(self, inputs: torch.Tensor) -> torch.Tensor:
        """Leave input embeddings unchanged until attention."""
        return inputs

    def apply_to_qkv(self, projections: torch.Tensor) -> torch.Tensor:
        """Rotate adjacent channels of Q and K in [..., sequence, 3, heads, head_dim]."""
        query_key, value = projections.split((2, 1), dim=-3)
        even, odd = query_key.unflatten(-1, (-1, 2)).unbind(-1)
        rotated = torch.stack(
            (even * self.cos - odd * self.sin, even * self.sin + odd * self.cos), -1
        )
        return torch.cat((rotated.flatten(-2).to(value.dtype), value), dim=-3)


type Positions = AbsolutePositions | RotaryPositions


class AbsolutePositionEmbedding(nn.Module):
    """Learn one vector per position under the existing position_embedding.weight key."""

    def __init__(self, context_length: int, width: int) -> None:
        """Initialize the table like a standard embedding."""
        super().__init__()
        self.weight = nn.Parameter(torch.randn(context_length, width))

    def forward(self, position_ids: torch.Tensor) -> AbsolutePositions:
        """Look up the vectors for the input positions."""
        return AbsolutePositions(F.embedding(position_ids, self.weight))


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

    def forward(self, position_ids: torch.Tensor) -> RotaryPositions:
        """Select the rotations for the input positions."""
        return RotaryPositions(self.cos[position_ids], self.sin[position_ids])


def build_position_embedding(
    config: ModelConfig,
) -> AbsolutePositionEmbedding | RotaryEmbedding:
    """Select the position embedding once during model construction."""
    positions = config.position_embedding
    if isinstance(positions, RoPEConfig):
        return RotaryEmbedding(
            config.n_embd // config.n_head, config.context_length, theta=positions.theta
        )
    return AbsolutePositionEmbedding(config.context_length, config.n_embd)
