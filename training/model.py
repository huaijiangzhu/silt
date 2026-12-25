"""Small character-level language model. Packed training and batched generation."""

from collections.abc import Callable
from typing import Self

import torch
from config import LanguageModelConfig
from dataloader import SequencePacking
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

    def forward(
        self, x: torch.Tensor, packing: SequencePacking | None = None
    ) -> torch.Tensor:
        """Apply causal attention within each row or packed segment."""
        q, k, v = self.qkv(x).view(*x.shape[:-1], 3, self.num_heads, -1).unbind(-3)
        if packing is None:
            y = _causal_sdpa(q, k, v)
        elif q.is_cuda:
            from torch.nn.attention.varlen import varlen_attn

            y = varlen_attn(
                q,
                k,
                v,
                cu_seq_q=packing.cu_seqlens,
                cu_seq_k=packing.cu_seqlens,
                max_q=packing.max_seqlen,
                max_k=packing.max_seqlen,
                window_size=(-1, 0),
            )
        else:
            lengths = packing.cu_seqlens.diff().tolist()
            segments = zip(q.split(lengths), k.split(lengths), v.split(lengths))
            y = torch.cat([_causal_sdpa(*segment) for segment in segments])
        return self.drop(self.proj(y.flatten(-2)))


def _causal_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Apply SDPA to one sequence or equal-length rows in token-major layout."""
    output = F.scaled_dot_product_attention(
        q.transpose(-3, -2), k.transpose(-3, -2), v.transpose(-3, -2), is_causal=True
    )
    return output.transpose(-3, -2)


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
        self, x: torch.Tensor, packing: SequencePacking | None = None
    ) -> torch.Tensor:
        """Apply both residual updates."""
        x = x + self.attn(self.ln1(x), packing)
        return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
    """Map token IDs to contextual hidden states using causal attention."""

    def __init__(self, config: LanguageModelConfig) -> None:
        """Initialize embeddings and scale residual projections by depth."""
        super().__init__()
        d = config.n_embd
        self.token_embedding = nn.Embedding(config.vocab_size, d)
        self.position_embedding = nn.Embedding(config.context_length, d)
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
        self, input_ids: torch.Tensor, *, packing: SequencePacking | None = None
    ) -> torch.Tensor:
        """Return one contextual hidden state per token, preserving the token order."""
        if packing is None:
            if input_ids.ndim != 2 or input_ids.size(1) == 0:
                raise ValueError(
                    "Expected nonempty [batch, sequence] rows without packing"
                )
            positions = torch.arange(input_ids.size(1), device=input_ids.device)
        else:
            if input_ids.ndim != 1 or input_ids.shape != packing.position_ids.shape:
                raise ValueError("Packed input must have one position per token in [T]")
            positions = packing.position_ids

        embeddings = self.token_embedding(input_ids) + self.position_embedding(
            positions
        )
        hidden = self.drop(embeddings)
        for block in self.blocks:
            hidden = block(hidden, packing)
        return self.norm(hidden)


class LanguageModel(nn.Module):
    """Predict the next token with a bias-free vocabulary projection."""

    def __init__(self, config: LanguageModelConfig) -> None:
        """Optionally share the LM head with the input token embedding table."""
        super().__init__()
        self.transformer = Transformer(config)
        self.tie_word_embeddings = config.tie_word_embeddings
        # Keep the CPU dropout stream identical across head ablations.
        with torch.random.fork_rng(devices=[]):
            self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
            if self.tie_word_embeddings:
                self.lm_head.weight = self.transformer.token_embedding.weight
            else:
                nn.init.normal_(self.lm_head.weight, std=0.02)

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> Self:
        """Restore the alias when device or dtype conversion replaces Parameters."""
        super()._apply(fn, recurse=recurse)
        if self.tie_word_embeddings:
            self.lm_head.weight = self.transformer.token_embedding.weight
        return self

    def load_checkpoint_weights(self, weights: dict[str, torch.Tensor]) -> None:
        """Read current and legacy checkpoints, checking the expected head mode."""
        weights = weights.copy()
        if "token.weight" in weights:
            weights = {f"transformer.{key}": value for key, value in weights.items()}
        if "transformer.token.weight" in weights:
            weights["transformer.token_embedding.weight"] = weights.pop(
                "transformer.token.weight"
            )
            weights["transformer.position_embedding.weight"] = weights.pop(
                "transformer.pos.weight"
            )
        if self.tie_word_embeddings:
            if "lm_head.weight" in weights:
                raise ValueError("Unexpected independent LM head for a tied model")
            weights["lm_head.weight"] = weights["transformer.token_embedding.weight"]
        self.load_state_dict(weights)

    def forward(
        self, input_ids: torch.Tensor, *, packing: SequencePacking | None = None
    ) -> torch.Tensor:
        """Score every token in a [B, S] batch or a packed [T] stream."""
        hidden = self.transformer(input_ids, packing=packing)
        return self.lm_head(hidden)

    def next_token_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Project only the final position of each equal-length prefix."""
        hidden = self.transformer(input_ids)
        return self.lm_head(hidden[:, -1])
