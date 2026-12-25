"""Transformer decoder with tied token and output embeddings."""

from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from silt.config import LanguageModelConfig
from silt.data import PackedBatch
from silt.models.attention import FullAttention


class TransformerBlock(nn.Module):
    """Combine pre-normalized attention and feed-forward residuals."""

    def __init__(self, config: LanguageModelConfig) -> None:
        """Build the two residual branches with separate layer norms."""
        super().__init__()
        d = config.n_embd
        self.ln1 = nn.LayerNorm(d, bias=False)
        self.ln2 = nn.LayerNorm(d, bias=False)
        self.attn = FullAttention(config)
        self.mlp = nn.Sequential(
            nn.Linear(d, d * 4, bias=False),
            nn.GELU(),
            nn.Linear(4 * d, d, bias=False),
            nn.Dropout(config.dropout),
        )

    def forward(
        self, x: torch.Tensor, layout: PackedBatch | Literal["dense"]
    ) -> torch.Tensor:
        """Apply both residual updates."""
        x = x + self.attn(self.ln1(x), layout)
        return x + self.mlp(self.ln2(x))


class LanguageModel(nn.Module):
    """Predict the next character with shared input and output weights."""

    def __init__(self, config: LanguageModelConfig) -> None:
        """Initialize embeddings and scale residual projections by depth."""
        super().__init__()
        d = config.n_embd
        self.token = nn.Embedding(config.vocab_size, d)
        self.pos = nn.Embedding(config.context_length, d)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.n_layer)
        )
        self.norm = nn.LayerNorm(d, bias=False)
        for p in self.parameters():
            if p.ndim == 2:
                nn.init.normal_(p, std=0.02)
        for b in self.blocks:
            for p in (b.attn.proj.weight, b.mlp[2].weight):
                nn.init.normal_(p, std=0.02 / (2 * config.n_layer) ** 0.5)

    def forward(
        self, inputs: PackedBatch | torch.Tensor, *, for_generation: bool = False
    ) -> torch.Tensor:
        """Score packed samples or dense rows. Generation needs only the final logits."""
        if isinstance(inputs, PackedBatch):
            if for_generation:
                raise ValueError("Generation expects equal-length prefixes")
            tokens, positions = inputs.input_ids, inputs.position_ids
            layout = inputs
        else:
            tokens = inputs
            positions = torch.arange(tokens.size(1), device=tokens.device)
            layout = "dense"

        hidden = self.drop(self.token(tokens) + self.pos(positions))
        for block in self.blocks:
            hidden = block(hidden, layout)
        if for_generation:
            hidden = hidden[:, -1]
        hidden = self.norm(hidden)
        return F.linear(hidden, self.token.weight)
