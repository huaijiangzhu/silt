"""Train denoisers with a linear corruption schedule p(t) = t."""

import torch
from torch.nn import functional as F

from silt.config import BlockDiffusionConfig
from silt.data import PackedBatch, SequencePacking
from silt.data.blocks import pack_blocks
from silt.models import DiffusionModel


def sample_timesteps(count: int, rng: torch.Generator) -> torch.Tensor:
    """Draw one continuous time per sample or block in (0, 1] on CPU."""
    return 1 - torch.rand(count, generator=rng)


def sample_masks(
    packing: SequencePacking, rng: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample each position independently at its sample's noise level."""
    lengths = packing.cu_seqlens.diff().long()
    t = sample_timesteps(len(lengths), rng)
    token_times = t.repeat_interleave(lengths)
    mask = torch.rand(token_times.shape, generator=rng) < token_times
    return mask, 1 / token_times


def denoising_loss(
    model: DiffusionModel, batch: PackedBatch, rng: torch.Generator
) -> torch.Tensor:
    """Return the loss sum. The training loop normalizes by real target count."""
    if isinstance(model.config, BlockDiffusionConfig):
        return block_denoising_loss(model, batch, model.config, rng)
    loopholing = model.config.loopholing
    mask, weights = sample_masks(batch.packing, rng)
    device = model.lm_head.weight.device
    noisy = batch.target_ids.masked_fill(mask, model.mask_id).to(device)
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
    logits = model.lm_head(hidden_states[mask.to(device)])
    losses = F.cross_entropy(
        logits, batch.target_ids[mask].to(device), reduction="none"
    )
    return (losses * weights[mask].to(device)).sum()


def block_denoising_loss(
    model: DiffusionModel,
    batch: PackedBatch,
    config: BlockDiffusionConfig,
    rng: torch.Generator,
) -> torch.Tensor:
    """Corrupt each block independently and keep the prefix copies clean."""
    device = model.lm_head.weight.device
    mask_id = model.mask_id
    blocks = pack_blocks(
        batch.target_ids, batch.packing, config.tokens_per_block, mask_id
    )
    clean = blocks.clean_blocks
    real = clean != mask_id
    t = sample_timesteps(len(clean), rng)
    corrupt = torch.rand(clean.shape, generator=rng) < t[:, None]
    # Consume identical draws so paired runs see the same t and corruption sites.
    noise = torch.randint(model.lm_head.out_features, clean.shape, generator=rng)

    timesteps = None
    if config.noise_type == "uniform":
        # x0 prediction also trains the decision to keep an observed token.
        # Hide unused tail slots with independent noise, even at low t.
        noisy = torch.where(corrupt | ~real, noise, clean)
        times = t[:, None].expand_as(clean)
        prefix_times = torch.zeros_like(times[blocks.has_successor])
        timesteps = torch.cat([times, prefix_times]).flatten().to(device)
        targets = real
    else:
        noisy = clean.masked_fill(corrupt, mask_id)
        targets = real & corrupt

    inputs = torch.cat([noisy, clean[blocks.has_successor]]).flatten()
    states = model.compute_hidden_states(
        inputs.to(device), packing=blocks.packing.to(device), timesteps=timesteps
    )
    indices = targets.flatten().nonzero().flatten().to(device)
    logits = model.lm_head(states.index_select(0, indices))
    losses = F.cross_entropy(logits, clean[targets].to(device), reduction="none")
    if config.noise_type == "masked":
        # A block with zero masks contributes zero. Never redraw its timestep.
        losses = losses / t[:, None].expand_as(clean)[targets].to(device)
    return losses.sum()
