"""Prepare RoPE once per batch and reuse it in every attention layer."""

import torch
from torch import nn


class RotaryPositionEmbedding(nn.Module):
    """Precompute a complex rotation for each position and pair of head channels."""

    def __init__(self, head_dim: int, context_length: int, *, theta: float) -> None:
        """Assign one rotation frequency to each pair of channels."""
        super().__init__()
        channels = torch.arange(0, head_dim, 2, dtype=torch.float32)
        frequencies = theta ** (-channels / head_dim)
        angles = torch.outer(torch.arange(context_length), frequencies)
        rotations = torch.polar(torch.ones_like(angles), angles)
        self.rotations = nn.Buffer(rotations, persistent=False)

    def forward(self, positions_in_sample: torch.Tensor) -> torch.Tensor:
        """Select rotations using sample-local RoPE positions."""
        return self.rotations[positions_in_sample]


def apply_rope(x: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent channels of queries or keys shaped [..., positions, heads, width]."""
    pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    rotated = pairs * rotations.unsqueeze(-2)
    return torch.view_as_real(rotated).flatten(-2).to(x.dtype)
