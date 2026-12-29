"""Predict clean tokens from a noisy sequence."""

from collections.abc import Callable
from typing import Self

import torch
from torch import nn

from silt.config import MixedBlockDiffusionConfig
from silt.data import SequencePacking
from silt.data.diffusion import BlockPacking
from silt.models.initialization import build_lm_head, initialize_weights
from silt.models.transformer import Transformer


class DiffusionModel(nn.Module):
    """Predict shifted tokens or denoise a block given its clean prefix."""

    def __init__(self, config: MixedBlockDiffusionConfig, *, vocab_size: int) -> None:
        """Keep noise embeddings separate from the output vocabulary."""
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(vocab_size, config.n_embd)
        self.mask_id = vocab_size
        self.mask_embedding = nn.Parameter(torch.empty(config.n_embd))
        nn.init.normal_(self.mask_embedding, std=0.02)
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

    def compute_hidden_states(
        self,
        input_ids: torch.Tensor,
        *,
        packing: SequencePacking | BlockPacking | None = None,
    ) -> torch.Tensor:
        """Use causal packing for clean next-token inputs and mask embeddings for denoising."""
        if isinstance(packing, SequencePacking):
            return self.transformer(self.token_embedding(input_ids), packing=packing)

        masked = input_ids == self.mask_id
        # Use a valid lookup index until we substitute the shared mask vector.
        input_embeddings = self.token_embedding(input_ids.masked_fill(masked, 0))
        input_embeddings = torch.where(
            masked.unsqueeze(-1), self.mask_embedding, input_embeddings
        )
        return self.transformer(input_embeddings, packing=packing)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        packing: SequencePacking | BlockPacking | None = None,
    ) -> torch.Tensor:
        """Return clean-token logits at all positions."""
        hidden_states = self.compute_hidden_states(input_ids, packing=packing)
        return self.lm_head(hidden_states)
