"""Predict clean tokens from a noisy sequence."""

from collections.abc import Callable
from typing import Self

import torch
from torch import nn
from torch.nn import functional as F

from silt.config import BlockDiffusionConfig, DiffusionConfig
from silt.data import SequencePacking
from silt.models.initialization import build_lm_head, initialize_weights
from silt.models.transformer import Transformer


class DiffusionModel(nn.Module):
    """Denoise token IDs with bidirectional attention and optional hidden feedback."""

    def __init__(
        self, config: DiffusionConfig | BlockDiffusionConfig, *, vocab_size: int
    ) -> None:
        """Keep noise embeddings separate from the output vocabulary."""
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(vocab_size, config.n_embd)
        self.mask_id = vocab_size
        embedding = nn.Parameter(torch.empty(config.n_embd))
        nn.init.normal_(embedding, std=0.02)
        if isinstance(config, BlockDiffusionConfig) and config.noise_type == "uniform":
            self.timestep_embedding = embedding
            self.mask_embedding = None
        else:
            self.timestep_embedding = None
            self.mask_embedding = embedding
        self.transformer = Transformer(config, causal=False)
        initialize_weights(self.token_embedding, self.transformer)
        self.lm_head = build_lm_head(
            self.token_embedding, tie_word_embeddings=config.tie_word_embeddings
        )

    def _apply(
        self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True
    ) -> Self:
        """Retie the head if a device or dtype conversion replaced its weight."""
        super()._apply(fn, recurse=recurse)
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        return self

    def compute_hidden_states(
        self,
        input_ids: torch.Tensor,
        *,
        packing: SequencePacking | None = None,
        timesteps: torch.Tensor | None = None,
        previous_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embed the noisy inputs and feedback before selecting positions to score."""
        if self.timestep_embedding is not None:
            if timesteps is None or timesteps.shape != input_ids.shape:
                raise ValueError("Uniform diffusion requires a timestep per token")
            input_embeddings = self.token_embedding(input_ids)
            input_embeddings = (
                input_embeddings + timesteps.unsqueeze(-1) * self.timestep_embedding
            )
        else:
            masked = input_ids == self.mask_id
            input_embeddings = self.token_embedding(input_ids.masked_fill(masked, 0))
            input_embeddings = torch.where(
                masked.unsqueeze(-1), self.mask_embedding, input_embeddings
            )
        if previous_hidden_states is not None:
            input_embeddings = input_embeddings + F.layer_norm(
                previous_hidden_states, (input_embeddings.size(-1),)
            )
        return self.transformer(input_embeddings, packing=packing)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        packing: SequencePacking | None = None,
        timesteps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return clean-token logits at all positions."""
        hidden_states = self.compute_hidden_states(
            input_ids, packing=packing, timesteps=timesteps
        )
        return self.lm_head(hidden_states)
