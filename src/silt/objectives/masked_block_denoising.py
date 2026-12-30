"""Train one language model on clean next tokens and masked blocks."""

import torch
from torch import nn
from torch.nn import functional as F

from silt.models import LanguageModel
from silt.objectives.attention_masks import build_block_denoising_attention_mask
from silt.objectives.block_attention import MASK_ID
from silt.objectives.masking import DenoisingBatch
from silt.tokenizers import SpecialToken


class MaskedBlockDenoising(nn.Module):
    """Own the training-only mask embedding and the model it trains."""

    def __init__(self, model: LanguageModel) -> None:
        """Initialize a separate input vector without expanding the output vocabulary."""
        super().__init__()
        self.model = model
        self.mask_embedding = nn.Parameter(
            model.token_embedding.weight.new_empty(model.config.n_embd)
        )
        nn.init.normal_(self.mask_embedding, std=0.02)

    def prediction_logits(self, batch: DenoisingBatch) -> torch.Tensor:
        """Embed clean and masked inputs, projecting only supervised positions."""
        masked = batch.input_ids == MASK_ID
        # Use a valid index for the lookup. Only the mask vector receives
        # the input gradient at these positions.
        token_embeddings = self.model.token_embedding(
            batch.input_ids.masked_fill(masked, SpecialToken.PAD)
        )
        inputs = torch.where(
            masked.unsqueeze(-1), self.mask_embedding, token_embeddings
        )
        hidden_states = self.model.transformer(
            inputs,
            rope_positions=batch.rope_positions,
            attention_mask=build_block_denoising_attention_mask(batch.visible_ranges),
        )
        predictions = hidden_states.index_select(0, batch.supervised_token_indices)
        return self.model.lm_head(predictions)

    def forward(self, batch: DenoisingBatch) -> torch.Tensor:
        """Sum unit-weight next-token losses and denoising losses normalized per block."""
        logits = self.prediction_logits(batch)
        losses = F.cross_entropy(logits, batch.target_ids, reduction="none")
        return (losses * batch.loss_weights).sum()
