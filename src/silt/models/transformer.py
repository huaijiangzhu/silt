"""Shared Transformer layers for causal prediction and denoising."""

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask

from silt.config import ModelConfig
from silt.models.attention import (
    AttentionMask,
    FullAttention,
)
from silt.models.rotary_position_embedding import RotaryPositionEmbedding

RMS_NORM_EPS = 1e-5


class TransformerBlock(nn.Module):
    """Combine pre-normalized attention and feed-forward residuals."""

    def __init__(self, config: ModelConfig) -> None:
        """Give attention and the MLP independent RMSNorm scales."""
        super().__init__()
        d = config.n_embd
        self.attention_norm = nn.RMSNorm(d, eps=RMS_NORM_EPS)
        self.mlp_norm = nn.RMSNorm(d, eps=RMS_NORM_EPS)
        self.attn = FullAttention(config)
        self.mlp = nn.Sequential(
            nn.Linear(d, d * 4, bias=False),
            nn.GELU(),
            nn.Linear(4 * d, d, bias=False),
            nn.Dropout(config.dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        rotations: torch.Tensor,
        attention_mask: AttentionMask,
    ) -> torch.Tensor:
        """Apply both residual updates."""
        x = x + self.attn(self.attention_norm(x), rotations, attention_mask)
        return x + self.mlp(self.mlp_norm(x))


class Transformer(nn.Module):
    """Share rotary position embeddings and one attention mask across all layers."""

    def __init__(self, config: ModelConfig) -> None:
        """Build the rotary position embedding layer, blocks and final normalization."""
        super().__init__()
        self.context_length = config.context_length
        self.rotary_position_embedding = RotaryPositionEmbedding(
            config.n_embd // config.n_head,
            self.context_length,
            theta=config.rope_theta,
        )
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.n_layer)
        )
        self.final_norm = nn.RMSNorm(config.n_embd, eps=RMS_NORM_EPS)

    def forward(
        self,
        input_embeddings: torch.Tensor,
        *,
        positions_in_sample: torch.Tensor,
        attention_mask: AttentionMask,
    ) -> torch.Tensor:
        """Use the caller's positions and visibility in every attention layer."""
        if isinstance(attention_mask, BlockMask):
            if input_embeddings.ndim != 2:
                raise ValueError("Expected packed [tokens, width] embeddings")
            if not input_embeddings.is_cuda:
                raise RuntimeError(
                    "Packed attention requires CUDA. Use batched inputs for CPU generation."
                )
        elif input_embeddings.ndim != 3 or input_embeddings.size(1) == 0:
            raise ValueError("Expected nonempty [batch, sequence, width] embeddings")
        elif input_embeddings.size(1) > self.context_length:
            raise ValueError("Sequence exceeds context_length")

        length = input_embeddings.size(-2)
        if positions_in_sample.shape != (length,) or attention_mask.shape[-2:] != (
            length,
            length,
        ):
            raise ValueError(
                "Positions and attention mask must match the number of tokens"
            )

        rotations = self.rotary_position_embedding(positions_in_sample)
        hidden_states = self.drop(input_embeddings)
        for block in self.blocks:
            hidden_states = block(hidden_states, rotations, attention_mask)
        return self.final_norm(hidden_states)
