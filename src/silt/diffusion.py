"""Score masked targets and shifted next-token targets in one forward pass."""

import torch
from torch.nn import functional as F

from silt.data.diffusion import DenoisingBatch
from silt.models import DiffusionModel


def denoising_loss(model: DiffusionModel, batch: DenoisingBatch) -> torch.Tensor:
    """Sum weighted cross-entropy over the prediction slots chosen by the loader."""
    hidden_states = model.compute_hidden_states(batch.input_ids, packing=batch.packing)
    predictions = hidden_states.index_select(0, batch.prediction_slots)
    logits = model.lm_head(predictions)
    losses = F.cross_entropy(logits, batch.target_ids, reduction="none")
    return (losses * batch.loss_weights).sum()
