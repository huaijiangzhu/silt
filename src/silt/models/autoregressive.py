"""Causal next-token prediction."""

from collections.abc import Callable
from typing import Self

import torch
from torch import nn

from silt.config import AutoregressiveConfig, PermutationARConfig
from silt.data import SequencePacking
from silt.models.initialization import build_lm_head, initialize_weights
from silt.models.transformer import Transformer


class AutoregressiveModel(nn.Module):
    """Predict the next token from each prefix."""

    def __init__(
        self, config: AutoregressiveConfig | PermutationARConfig, *, vocab_size: int
    ) -> None:
        """Compose the input table, causal Transformer and vocabulary projection."""
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(vocab_size, config.n_embd)
        self.transformer = Transformer(config, causal=True)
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

    def forward(
        self, input_ids: torch.Tensor, *, packing: SequencePacking | None = None
    ) -> torch.Tensor:
        """Return next-token logits at each position."""
        input_embeddings = self.token_embedding(input_ids)
        hidden_states = self.transformer(input_embeddings, packing=packing)
        return self.lm_head(hidden_states)

    def next_token_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Project only the final position of each equal-length prefix."""
        input_embeddings = self.token_embedding(input_ids)
        hidden_states = self.transformer(input_embeddings)
        return self.lm_head(hidden_states[:, -1])
