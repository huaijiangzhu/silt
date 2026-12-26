"""Transformer with optional input and output weight sharing."""

from collections.abc import Callable
from typing import Self

import torch
from torch import nn

from silt.config import LanguageModelConfig
from silt.data import SequencePacking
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
        self, x: torch.Tensor, packing: SequencePacking | None = None
    ) -> torch.Tensor:
        """Apply both residual updates."""
        x = x + self.attn(self.ln1(x), packing)
        return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
    """Map token IDs to contextual hidden states within sample boundaries."""

    def __init__(self, config: LanguageModelConfig) -> None:
        """Initialize embeddings and scale residual projections by depth."""
        super().__init__()
        d = config.n_embd
        self.token_embedding = nn.Embedding(config.vocab_size, d)
        self.mask_id = config.vocab_size
        self.mask_embedding = None
        if config.diffusion:
            self.mask_embedding = nn.Parameter(torch.empty(d))
            nn.init.normal_(self.mask_embedding, std=0.02)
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
        self,
        input_ids: torch.Tensor,
        *,
        packing: SequencePacking | None = None,
        previous_hidden_states: torch.Tensor | None = None,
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

        if self.mask_embedding is not None:
            # The mask is input-only and never takes a BPE or output ID.
            masked = input_ids == self.mask_id
            tokens = self.token_embedding(input_ids.masked_fill(masked, 0))
            tokens = torch.where(masked.unsqueeze(-1), self.mask_embedding, tokens)
            if previous_hidden_states is not None:
                tokens = tokens + torch.nn.functional.layer_norm(
                    previous_hidden_states, (tokens.size(-1),)
                )
        else:
            tokens = self.token_embedding(input_ids)
        hidden_states = self.drop(tokens + self.position_embedding(positions))
        for block in self.blocks:
            hidden_states = block(hidden_states, packing)
        return self.norm(hidden_states)


class LanguageModel(nn.Module):
    """Predict tokens with a bias-free vocabulary projection."""

    def __init__(self, config: LanguageModelConfig) -> None:
        """Optionally share the LM head with the input token embedding table."""
        super().__init__()
        self.diffusion = config.diffusion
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
        hidden_states = self.transformer(input_ids, packing=packing)
        return self.lm_head(hidden_states)

    def next_token_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Project only the final position of each equal-length prefix."""
        if self.diffusion:
            raise ValueError("Use masked denoising for a diffusion checkpoint")
        hidden_states = self.transformer(input_ids)
        return self.lm_head(hidden_states[:, -1])
