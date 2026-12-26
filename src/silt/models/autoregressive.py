"""Causal next-token prediction."""

import torch
from torch import nn

from silt.config import AutoregressiveConfig
from silt.data import SequencePacking
from silt.models.transformer import BaseLanguageModel, TransformerBackbone


class Transformer(TransformerBackbone):
    """Encode prefixes with causal attention."""

    def __init__(self, config: AutoregressiveConfig, *, vocab_size: int) -> None:
        """Build a causal Transformer with one embedding per vocabulary entry."""
        super().__init__(config, nn.Embedding(vocab_size, config.n_embd), causal=True)

    def forward(
        self, input_ids: torch.Tensor, *, packing: SequencePacking | None = None
    ) -> torch.Tensor:
        """Return one hidden state per prefix."""
        return self._contextualize(self.token_embedding(input_ids), packing)


class LanguageModel(BaseLanguageModel[Transformer]):
    """Predict the next token from each prefix."""

    def __init__(self, config: AutoregressiveConfig, *, vocab_size: int) -> None:
        """Attach the vocabulary projection to the causal Transformer."""
        super().__init__(config, Transformer(config, vocab_size=vocab_size))
        self.config = config

    def next_token_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Project only the final position of each equal-length prefix."""
        hidden_states = self.transformer(input_ids)
        return self.lm_head(hidden_states[:, -1])
