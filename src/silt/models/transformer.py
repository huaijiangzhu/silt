"""Shared Transformer layers for causal prediction and denoising."""

import torch
from torch import nn

from silt.config import ModelConfig
from silt.data import SequencePacking
from silt.models.attention import FullAttention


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
        self, x: torch.Tensor, packing: SequencePacking | None = None
    ) -> torch.Tensor:
        """Apply both residual updates."""
        x = x + self.attn(self.ln1(x), packing)
        return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
    """Add learned positions here or apply rotary positions inside attention."""

    def __init__(self, config: ModelConfig, *, causal: bool) -> None:
        """Construct the optional position table, attention stack and final norm."""
        super().__init__()
        self.position_embedding = (
            nn.Embedding(config.context_length, config.n_embd)
            if config.position_embedding == "learned"
            else None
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
        elif (
            input_embeddings.ndim != 2
            or input_embeddings.shape[:-1] != packing.position_ids.shape
        ):
            raise ValueError("Expected one packed embedding per position")

        if self.position_embedding is not None:
            positions = (
                torch.arange(input_embeddings.size(1), device=input_embeddings.device)
                if packing is None
                else packing.position_ids
            )
            input_embeddings = input_embeddings + self.position_embedding(positions)
        hidden_states = self.drop(input_embeddings)
        for block in self.blocks:
            hidden_states = block(hidden_states, packing)
        return self.norm(hidden_states)
