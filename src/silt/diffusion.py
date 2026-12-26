"""Masked diffusion with optional hidden-state feedback (Loopholing, Eq. 5–8)."""

import torch
from torch.nn import functional as F

from silt.data import PackedBatch, SequencePacking
from silt.models import DiffusionModel


def sample_masks(
    packing: SequencePacking, rng: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose k uniformly in [1, length] and k random positions per segment.

    The length/k weight gives each segment its length times the mean masked
    loss. This integrates out the noise level for a time-independent denoiser
    with a linear absorbing schedule. Draw on CPU for device-independent replay.
    """
    lengths = packing.cu_seqlens.diff().long()
    n = packing.position_ids.numel()
    k = (torch.rand(len(lengths), generator=rng) * lengths).long() + 1
    segments = torch.arange(len(lengths)).repeat_interleave(lengths)
    # Regroup a uniform permutation without changing its order inside each segment.
    perm = torch.randperm(n, generator=rng)
    order = perm[segments[perm].argsort(stable=True)]
    ranks = torch.empty(n, dtype=torch.long)
    ranks[order] = packing.position_ids
    mask = ranks < k[segments]
    return mask, (lengths / k)[segments]


def denoising_loss(
    model: DiffusionModel, batch: PackedBatch, rng: torch.Generator
) -> torch.Tensor:
    """Corrupt a CPU batch and return the masked loss sum on the model device."""
    loopholing = model.config.loopholing
    # target_ids already contains the complete, non-overlapping text and EOS.
    mask, weights = sample_masks(batch.packing, rng)
    device = model.lm_head.weight.device
    noisy = batch.target_ids.masked_fill(mask, model.mask_id).to(device)
    targets = batch.target_ids.masked_fill(~mask, -100).to(device)
    packing = batch.packing.to(device)
    previous_hidden_states = None
    # Consume one draw in both baselines so later batches get identical masks.
    draw = torch.rand((), generator=rng).item()
    if (
        loopholing.feedback == "hidden_states"
        and draw < loopholing.self_conditioning_probability
    ):
        with torch.no_grad():
            previous_hidden_states = model.compute_hidden_states(noisy, packing=packing)
    hidden_states = model.compute_hidden_states(
        noisy, packing=packing, previous_hidden_states=previous_hidden_states
    )
    logits = model.lm_head(hidden_states)
    losses = F.cross_entropy(logits, targets, reduction="none")
    return (losses * weights.to(device)).sum()
