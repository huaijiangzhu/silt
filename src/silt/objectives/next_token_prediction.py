"""Causal training and validation on clean token pairs."""

import torch
from torch import nn
from torch.nn import functional as F

from silt.data import PackedBatch
from silt.models import LanguageModel
from silt.objectives.attention_masks import (
    build_next_token_positions_and_attention_mask,
)


class NextTokenPrediction(nn.Module):
    """Score each target, including EOS, using only its causal prefix."""

    def __init__(self, model: LanguageModel) -> None:
        """Use the same language model for training and validation."""
        super().__init__()
        self.model = model

    def prediction_logits(self, batch: PackedBatch) -> torch.Tensor:
        """Score every input position with a fresh causal prefix per sample."""
        rope_positions, attention_mask = build_next_token_positions_and_attention_mask(
            batch
        )
        return self.model(
            batch.input_ids,
            rope_positions=rope_positions,
            attention_mask=attention_mask,
        )

    def forward(self, batch: PackedBatch) -> torch.Tensor:
        """Sum negative log probabilities so callers can weight by token count."""
        logits = self.prediction_logits(batch)
        return F.cross_entropy(logits, batch.target_ids, reduction="sum")
