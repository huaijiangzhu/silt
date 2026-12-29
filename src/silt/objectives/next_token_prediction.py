"""Causal training and validation on clean token pairs."""

import torch
from torch import nn
from torch.nn import functional as F

from silt.data import PackedBatch
from silt.models import LanguageModel


class NextTokenPrediction(nn.Module):
    """Score each target, including EOS, using only its causal prefix."""

    def __init__(self, model: LanguageModel) -> None:
        """Use the same language model for training and validation."""
        super().__init__()
        self.model = model

    def forward(self, batch: PackedBatch) -> torch.Tensor:
        """Sum negative log probabilities so callers can weight by token count."""
        logits = self.model(batch.input_ids, packing=batch.packing)
        return F.cross_entropy(logits, batch.target_ids, reduction="sum")
