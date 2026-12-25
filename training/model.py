"""Small character-level language model. One document per sequence, right padding only."""

import torch
from config import LanguageModelConfig
from torch import nn
from torch.nn import functional as F


class FullAttention(nn.Module):
    """Apply causal multi-head attention to the full prefix."""

    def __init__(self, config: LanguageModelConfig) -> None:
        """Project queries, keys and values together, then mix the heads."""
        super().__init__()
        d = config.n_embd
        self.num_heads = config.n_head
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Attend to earlier positions and merge the heads."""
        batch_size, sequence_length, width = x.shape
        q, k, v = (
            a.view(
                batch_size, sequence_length, self.num_heads, width // self.num_heads
            ).transpose(1, 2)
            for a in self.qkv(x).chunk(3, -1)
        )
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.drop.p if self.training else 0.0
        )
        merged = y.transpose(1, 2).reshape(batch_size, sequence_length, width)
        return self.drop(self.proj(merged))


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply both residual updates."""
        x = x + self.attn(self.ln1(x))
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
        self.blocks = nn.Sequential(
            *(TransformerBlock(config) for _ in range(config.n_layer))
        )
        self.norm = nn.LayerNorm(d, bias=False)
        for p in self.parameters():
            if p.ndim == 2:
                nn.init.normal_(p, std=0.02)
        for b in self.blocks:
            for p in (b.attn.proj.weight, b.mlp[2].weight):
                nn.init.normal_(p, std=0.02 / (2 * config.n_layer) ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits for every input position."""
        positions = torch.arange(x.size(1), device=x.device)
        embeddings = self.token(x) + self.pos(positions)
        hidden = self.drop(embeddings)
        hidden = self.blocks(hidden)
        hidden = self.norm(hidden)
        return F.linear(hidden, self.token.weight)
