"""Score masked targets and shifted next-token targets in one forward pass."""

import torch
from torch.nn import functional as F

from silt.data import PackedBatch
from silt.data.diffusion import prepare_denoising_batch
from silt.models import DiffusionModel


def denoising_loss(
    model: DiffusionModel, batch: PackedBatch, rng: torch.Generator
) -> torch.Tensor:
    """Sum weighted cross-entropy. Training normalizes by the original target count."""
    prepared = prepare_denoising_batch(
        model.config, batch, model.mask_id, rng, training=model.training
    )
    device = model.lm_head.weight.device
    input_ids = prepared.input_ids.to(device)
    packing = prepared.packing.to(device)
    hidden_states = model.compute_hidden_states(input_ids, packing=packing)
    predictions = hidden_states.index_select(0, prepared.prediction_slots.to(device))
    logits = model.lm_head(predictions)
    losses = F.cross_entropy(logits, prepared.target_ids.to(device), reduction="none")
    return (losses * prepared.loss_weights.to(device)).sum()
