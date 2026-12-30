"""Train one language model on clean next tokens and masked blocks."""

import torch
from torch import nn
from torch.nn import functional as F

from silt.config import MaskedBlockDenoisingConfig
from silt.data import PackedBatch
from silt.models import LanguageModel
from silt.objectives.attention_masks import build_block_denoising_attention_mask
from silt.objectives.block_attention import (
    MASK_ID,
    MixedBlocks,
    pack_mixed_blocks,
    sample_block_sizes,
)
from silt.objectives.masking import compute_denoising_loss_weights, sample_timestep_mask
from silt.tokenizers import SpecialToken


class MaskedBlockDenoising(nn.Module):
    """Choose a training task per sample and score it without changing the clean batch."""

    def __init__(
        self, model: LanguageModel, config: MaskedBlockDenoisingConfig
    ) -> None:
        """Keep noise settings and the input-only mask embedding with the objective."""
        super().__init__()
        self.model = model
        self.config = config
        self.mask_embedding = nn.Parameter(
            model.token_embedding.weight.new_empty(model.config.n_embd)
        )
        nn.init.normal_(self.mask_embedding, std=0.02)

    def forward(self, batch: PackedBatch, *, batch_index: int) -> torch.Tensor:
        """Sum next-token and denoising losses for one clean CPU batch.

        Draw noise by batch index so prefetching and previous calls cannot
        change the task. Only the objective expands the packed samples.
        """
        rng = torch.Generator().manual_seed(self.config.noise_seed + batch_index)
        sample_count = len(batch.sample_offsets) - 1
        widths = sample_block_sizes(sample_count, self.config.block_sizes, rng)
        blocks = pack_mixed_blocks(batch, widths)

        # Every shifted AR target is scored. In a wider block only masked
        # targets contribute, and visible tokens supply the denoising context.
        selected = blocks.autoregressive.clone()
        weights = torch.ones_like(batch.target_ids, dtype=torch.float32)
        if len(blocks.targets_per_denoising_block):
            masked = sample_timestep_mask(blocks.targets_per_denoising_block, rng)
            diffusion = ~blocks.autoregressive
            selected[diffusion] = masked
            weights[diffusion] = compute_denoising_loss_weights(
                blocks.targets_per_denoising_block, masked
            )
            reveal = ~selected
            blocks.input_ids[blocks.target_to_input_index[reveal]] = batch.target_ids[
                reveal
            ]

        # Gather on CPU while the number of predictions is still known.
        device = self.mask_embedding.device
        hidden_state_indices = blocks.target_to_input_index[selected].to(
            device, non_blocking=True
        )
        targets = batch.target_ids[selected].to(device, non_blocking=True)
        weights = weights[selected].to(device, non_blocking=True)
        hidden_states = self.encode_blocks(blocks)
        logits = self.model.lm_head(hidden_states.index_select(0, hidden_state_indices))
        losses = F.cross_entropy(logits, targets, reduction="none")
        return (losses * weights).sum()

    def encode_blocks(self, blocks: MixedBlocks) -> torch.Tensor:
        """Embed clean and corrupted copies and apply their visibility rules."""
        device = self.mask_embedding.device
        input_ids = blocks.input_ids.to(device, non_blocking=True)
        positions_in_sample = blocks.positions_in_sample.to(device, non_blocking=True)
        ranges = blocks.visible_ranges.to(device, non_blocking=True)

        # Use a valid token for the lookup. Only the mask vector receives
        # the input gradient at masked positions.
        masked = input_ids == MASK_ID
        token_embeddings = self.model.token_embedding(
            input_ids.masked_fill(masked, SpecialToken.PAD)
        )
        inputs = torch.where(
            masked.unsqueeze(-1), self.mask_embedding, token_embeddings
        )
        return self.model.transformer(
            inputs,
            positions_in_sample=positions_in_sample,
            attention_mask=build_block_denoising_attention_mask(ranges),
        )
