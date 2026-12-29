"""Prepare shifted next-token targets and masked blocks for a single forward."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import torch

from silt.data.collator import build_next_token_batch
from silt.data.diffusion.blocks import (
    BlockPacking,
    pack_mixed_blocks,
    sample_block_sizes,
)
from silt.data.packing import SourceGroup


@dataclass(frozen=True)
class DenoisingBatch:
    """Hidden state prediction_slots[i] predicts target_ids[i] with loss_weights[i]."""

    input_ids: torch.Tensor
    packing: BlockPacking
    prediction_slots: torch.Tensor
    target_ids: torch.Tensor
    loss_weights: torch.Tensor
    num_targets: int
    tokens_by_source: dict[str, int]

    def to(self, device: str | torch.device, *, non_blocking: bool = False) -> Self:
        """Transfer all model inputs together, leaving accounting metadata on CPU."""
        return type(self)(
            input_ids=self.input_ids.to(device, non_blocking=non_blocking),
            packing=self.packing.to(device, non_blocking=non_blocking),
            prediction_slots=self.prediction_slots.to(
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


def sample_timestep_mask(
    lengths: torch.Tensor, rng: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask real targets independently at their block's noise level.

    For the linear schedule p(t) = t, the absorbing loss weight p'(t)/p(t)
    is 1/t. A block with zero selected targets contributes zero loss.
    """
    t = sample_timesteps(len(lengths), rng)
    mask_probability = t.repeat_interleave(lengths)
    selected = torch.rand(mask_probability.shape, generator=rng) < mask_probability
    return selected, 1 / mask_probability


def build_denoising_batch(
    groups: Sequence[SourceGroup],
    *,
    mask_id: int,
    block_sizes: tuple[int, ...],
    seed: int,
) -> DenoisingBatch:
    """Choose a block size per sample and build the inputs and targets for one update.

    Width one predicts every next token. Wider blocks predict only masked tokens.
    Count all original targets by source before masking.
    """
    # The first group is the absolute position of this batch in the mixture.
    # Earlier batches can consume arbitrary amounts of noise without affecting it.
    rng = torch.Generator().manual_seed(seed + groups[0].index)
    batch = build_next_token_batch(groups)
    count = len(batch.packing.sample_offsets) - 1
    widths = sample_block_sizes(count, block_sizes, rng)
    blocks = pack_mixed_blocks(batch, widths, mask_id)

    # Width one already has shifted clean inputs. Give each AR target unit
    # weight, even when a neighboring diffusion block has no masked tokens.
    selected = blocks.autoregressive.clone()
    weights = torch.ones_like(batch.target_ids, dtype=torch.float32)
    if len(blocks.diffusion_lengths):
        masked, mask_weights = sample_timestep_mask(blocks.diffusion_lengths, rng)
        diffusion = ~blocks.autoregressive
        selected[diffusion] = masked
        weights[diffusion] = mask_weights

    # Only real, unselected diffusion targets are revealed. Tail padding
    # has no target slot and remains masked even when the block is clean.
    reveal = ~selected
    blocks.input_ids[blocks.target_slots[reveal]] = batch.target_ids[reveal]
    return DenoisingBatch(
        input_ids=blocks.input_ids,
        packing=blocks.packing,
        prediction_slots=blocks.target_slots[selected],
        target_ids=batch.target_ids[selected],
        loss_weights=weights[selected],
        num_targets=batch.num_targets,
        tokens_by_source=batch.tokens_by_source,
    )
