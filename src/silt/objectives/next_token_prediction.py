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
        positions_in_sample, attention_mask = (
            build_next_token_positions_and_attention_mask(batch)
        )
        return self.model(
            batch.input_ids,
            positions_in_sample=positions_in_sample,
            attention_mask=attention_mask,
        )

    def forward(self, batch: PackedBatch, *, batch_index: int = 0) -> torch.Tensor:
        """Sum NLL over every clean pair. Target selection is independent of batch_index."""
        batch = batch.to(self.model.token_embedding.weight.device, non_blocking=True)
        logits = self.prediction_logits(batch)
        return F.cross_entropy(logits, batch.target_ids, reduction="sum")
