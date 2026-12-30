"""Prepare shifted next-token targets and masked blocks for a single forward."""

from dataclasses import dataclass
from typing import Self

import torch

from silt.data.packing import PackedBatch
from silt.objectives.block_attention import (
    pack_mixed_blocks,
    sample_block_sizes,
)


@dataclass(frozen=True)
class DenoisingBatch:
    """Inputs and supervision for one packed stream.

    rope_positions gives each input's position within its original sample.
    supervised_token_indices selects packed token positions for the LM head.
    target_ids and loss_weights follow that selection in the same order.
    """

    input_ids: torch.Tensor
    rope_positions: torch.Tensor
    visible_ranges: torch.Tensor
    supervised_token_indices: torch.Tensor
    target_ids: torch.Tensor
    loss_weights: torch.Tensor
    num_targets: int
    tokens_by_source: dict[str, int]

    def to(self, device: str | torch.device, *, non_blocking: bool = False) -> Self:
        """Transfer all model inputs together, leaving accounting metadata on CPU."""
        return type(self)(
            input_ids=self.input_ids.to(device, non_blocking=non_blocking),
            rope_positions=self.rope_positions.to(device, non_blocking=non_blocking),
            visible_ranges=self.visible_ranges.to(device, non_blocking=non_blocking),
            supervised_token_indices=self.supervised_token_indices.to(
                device, non_blocking=non_blocking
            ),
            target_ids=self.target_ids.to(device, non_blocking=non_blocking),
            loss_weights=self.loss_weights.to(device, non_blocking=non_blocking),
            num_targets=self.num_targets,
            tokens_by_source=self.tokens_by_source,
        )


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


def build_denoising_batch(
    batch: PackedBatch,
    *,
    batch_index: int,
    block_sizes: tuple[int, ...],
    seed: int,
) -> DenoisingBatch:
    """Choose a block size per sample and build the inputs and targets for one update.

    Width one predicts every next token. Wider blocks predict only masked tokens.
    Count all original targets by source before masking.
    """
    rng = torch.Generator().manual_seed(seed + batch_index)
    count = len(batch.sample_offsets) - 1
    widths = sample_block_sizes(count, block_sizes, rng)
    blocks = pack_mixed_blocks(batch, widths)

    # Width one already has shifted clean inputs. Give each AR target unit
    # weight, even when a neighboring diffusion block has no masked tokens.
    selected = blocks.autoregressive.clone()
    weights = torch.ones_like(batch.target_ids, dtype=torch.float32)
    if len(blocks.diffusion_lengths):
        masked = sample_timestep_mask(blocks.diffusion_lengths, rng)
        diffusion = ~blocks.autoregressive
        selected[diffusion] = masked
        weights[diffusion] = compute_denoising_loss_weights(
            blocks.diffusion_lengths, masked
        )

    # Only real, unselected diffusion targets are revealed. Tail padding
    # has no target and remains masked even when the block is clean.
    reveal = ~selected
    blocks.input_ids[blocks.target_to_input_index[reveal]] = batch.target_ids[reveal]
    return DenoisingBatch(
        input_ids=blocks.input_ids,
        rope_positions=blocks.rope_positions,
        visible_ranges=blocks.visible_ranges,
        supervised_token_indices=blocks.target_to_input_index[selected],
        target_ids=batch.target_ids[selected],
        loss_weights=weights[selected],
        num_targets=batch.num_targets,
        tokens_by_source=batch.tokens_by_source,
    )
