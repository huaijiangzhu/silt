"""A language model shared by training, validation and generation."""

from collections.abc import Callable
from typing import Self

import torch
from torch import nn

from silt.config import ModelConfig
from silt.models.attention import AttentionMask
from silt.models.initialization import build_lm_head, initialize_weights
from silt.models.transformer import Transformer


class LanguageModel(nn.Module):
    """Predict the next token from each prefix."""

    def __init__(self, config: ModelConfig, *, vocab_size: int) -> None:
        """Compose the input table, Transformer and vocabulary projection."""
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(vocab_size, config.n_embd)
        self.transformer = Transformer(config)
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
        self,
        input_ids: torch.Tensor,
        *,
        positions_in_sample: torch.Tensor,
        attention_mask: AttentionMask,
    ) -> torch.Tensor:
        """Project every input position using the supplied attention mask."""
        hidden_states = self.transformer(
            self.token_embedding(input_ids),
            positions_in_sample=positions_in_sample,
            attention_mask=attention_mask,
        )
        return self.lm_head(hidden_states)
