"""Sample independent masks and normalize the loss within each denoising block."""

import torch


def sample_timesteps(count: int, rng: torch.Generator) -> torch.Tensor:
    """Draw one independent time in (0, 1] per diffusion block."""
    return 1 - torch.rand(count, generator=rng)


def sample_timestep_mask(lengths: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """Mask real targets independently at their block's sampled noise level."""
    t = sample_timesteps(len(lengths), rng)
    mask_probability = t.repeat_interleave(lengths)
    return torch.rand(mask_probability.shape, generator=rng) < mask_probability


def compute_denoising_loss_weights(
    block_lengths: torch.Tensor, masked: torch.Tensor
) -> torch.Tensor:
    """Assign (L + 1) / K to each of the K masked targets among L real targets.

    With uniform t and masking probability t, this is E[1/t | mask] for K > 0.
    The model only observes the corruption. Empty masks contribute zero.
    """
    masked_counts = torch.segment_reduce(masked.float(), "sum", lengths=block_lengths)
    block_weights = (block_lengths + 1) / masked_counts.clamp_min(1)
    return block_weights.repeat_interleave(block_lengths) * masked
