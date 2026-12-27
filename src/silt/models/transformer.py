"""Shared Transformer layers for causal prediction and denoising."""

import torch
from torch import nn

from silt.config import ModelConfig
from silt.data import SequencePacking
from silt.models.attention import FullAttention
from silt.models.rotary_position_embedding import (
    RotaryPositionEmbedding,
    RotaryPositionEmbeddingLayer,
)


class TransformerBlock(nn.Module):
    """Combine pre-normalized attention and feed-forward residuals."""

    def __init__(self, config: ModelConfig, *, causal: bool) -> None:
        """Build the two residual branches with separate layer norms."""
        super().__init__()
        d = config.n_embd
        self.ln1 = nn.LayerNorm(d, bias=False)
        self.ln2 = nn.LayerNorm(d, bias=False)
        self.attn = FullAttention(config, causal=causal)
        self.mlp = nn.Sequential(
            nn.Linear(d, d * 4, bias=False),
            nn.GELU(),
            nn.Linear(4 * d, d, bias=False),
            nn.Dropout(config.dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryPositionEmbedding,
        packing: SequencePacking | None = None,
    ) -> torch.Tensor:
        """Apply both residual updates."""
        x = x + self.attn(self.ln1(x), rope, packing)
        return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
    """Share rotary position embeddings across all attention layers."""

    def __init__(self, config: ModelConfig, *, causal: bool) -> None:
        """Build the rotary position embedding layer, blocks and final normalization."""
        super().__init__()
        self.context_length = config.context_length
        self.rotary_position_embedding = RotaryPositionEmbeddingLayer(
            config.n_embd // config.n_head,
            config.context_length,
            theta=config.rope_theta,
        )
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(config, causal=causal) for _ in range(config.n_layer)
        )
        self.norm = nn.LayerNorm(config.n_embd, bias=False)

    def forward(
        self, input_embeddings: torch.Tensor, *, packing: SequencePacking | None = None
    ) -> torch.Tensor:
        """Preserve the shape of batched [B, S, D] or packed [T, D] embeddings."""
        if packing is None:
            if input_embeddings.ndim != 3 or input_embeddings.size(1) == 0:
                raise ValueError(
                    "Expected nonempty [batch, sequence, width] embeddings"
                )
            if input_embeddings.size(1) > self.context_length:
                raise ValueError("Sequence exceeds context_length")
            position_ids = torch.arange(
                input_embeddings.size(1), device=input_embeddings.device
            )
        else:
            position_ids = packing.position_ids
            if (
                input_embeddings.ndim != 2
                or input_embeddings.shape[:-1] != position_ids.shape
            ):
                raise ValueError("Expected one packed embedding per position")

        rope = self.rotary_position_embedding(position_ids)
        hidden_states = self.drop(input_embeddings)
        for block in self.blocks:
            hidden_states = block(hidden_states, rope, packing)
        return self.norm(hidden_states)
