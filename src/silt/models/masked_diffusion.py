"""Bidirectional masked token prediction with optional self-conditioning."""

import torch
from torch import nn
from torch.nn import functional as F

from silt.config import MaskedDiffusionConfig
from silt.data import SequencePacking
from silt.models.transformer import BaseLanguageModel, TransformerBackbone


class DiffusionTransformer(TransformerBackbone):
    """Encode a partially masked sequence, attending in both directions."""

    def __init__(self, config: MaskedDiffusionConfig, *, vocab_size: int) -> None:
        """Reserve an input-only mask just beyond the tokenizer vocabulary."""
        token_embedding = nn.Embedding(vocab_size, config.n_embd)
        mask_embedding = nn.Parameter(torch.empty(config.n_embd))
        nn.init.normal_(mask_embedding, std=0.02)
        super().__init__(config, token_embedding, causal=False)
        self.mask_id = vocab_size
        self.mask_embedding = mask_embedding

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        packing: SequencePacking | None = None,
        previous_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embed masks and add normalized feedback before applying attention."""
        masked = input_ids == self.mask_id
        # Use a valid lookup index until we substitute the shared mask vector.
        tokens = self.token_embedding(input_ids.masked_fill(masked, 0))
        tokens = torch.where(masked.unsqueeze(-1), self.mask_embedding, tokens)
        if previous_hidden_states is not None:
            tokens = tokens + F.layer_norm(previous_hidden_states, (tokens.size(-1),))
        return self._contextualize(tokens, packing)


class MaskedDiffusionModel(BaseLanguageModel[DiffusionTransformer]):
    """Predict clean tokens from a noisy sequence."""

    def __init__(self, config: MaskedDiffusionConfig, *, vocab_size: int) -> None:
        """Project hidden states onto the original vocabulary, excluding the mask."""
        super().__init__(config, DiffusionTransformer(config, vocab_size=vocab_size))
        self.config = config
