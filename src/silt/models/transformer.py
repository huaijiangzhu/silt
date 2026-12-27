"""Shared Transformer layers for causal prediction and denoising."""

import torch
from torch import nn
from torch.nn.attention.flex_attention import BlockMask

from silt.config import ModelSettings
from silt.data import SequencePacking
from silt.data.diffusion import BlockPacking
from silt.models.attention import FullAttention, build_packed_attention_mask
from silt.models.rotary_position_embedding import RotaryPositionEmbedding

RMS_NORM_EPS = 1e-5


class TransformerBlock(nn.Module):
    """Combine pre-normalized attention and feed-forward residuals."""

    def __init__(self, config: ModelSettings) -> None:
        """Give attention and the MLP independent RMSNorm scales."""
        super().__init__()
        d = config.n_embd
        self.attention_norm = nn.RMSNorm(d, eps=RMS_NORM_EPS)
        self.mlp_norm = nn.RMSNorm(d, eps=RMS_NORM_EPS)
        self.attn = FullAttention(config)
        self.mlp = nn.Sequential(
            nn.Linear(d, d * 4, bias=False),
            nn.GELU(),
            nn.Linear(4 * d, d, bias=False),
            nn.Dropout(config.dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        rotations: torch.Tensor,
        block_mask: BlockMask | None = None,
    ) -> torch.Tensor:
        """Apply both residual updates."""
        x = x + self.attn(self.attention_norm(x), rotations, block_mask)
        return x + self.mlp(self.mlp_norm(x))


class Transformer(nn.Module):
    """Share rotary position embeddings across all attention layers."""

    def __init__(self, config: ModelSettings) -> None:
        """Build the rotary position embedding layer, blocks and final normalization."""
        super().__init__()
        self.context_length = config.max_input_length
        self.rotary_position_embedding = RotaryPositionEmbedding(
            config.n_embd // config.n_head,
            self.context_length,
            theta=config.rope_theta,
        )
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.n_layer)
        )
        self.final_norm = nn.RMSNorm(config.n_embd, eps=RMS_NORM_EPS)

    def forward(
        self,
        input_embeddings: torch.Tensor,
        *,
        packing: SequencePacking | BlockPacking | None = None,
    ) -> torch.Tensor:
        """Preserve the shape of batched [B, S, D] or packed [T, D] embeddings."""
        if packing is None:
            block_mask = None
            if input_embeddings.ndim != 3 or input_embeddings.size(1) == 0:
                raise ValueError(
                    "Expected nonempty [batch, sequence, width] embeddings"
                )
            if input_embeddings.size(1) > self.context_length:
                raise ValueError("Sequence exceeds context_length")
            position_ids = torch.arange(
                input_embeddings.size(1), device=input_embeddings.device
            )
        else:
            position_ids = packing.position_ids
            if (
                input_embeddings.ndim != 2
                or input_embeddings.shape[:-1] != position_ids.shape
            ):
                raise ValueError("Expected one packed embedding per position")
            if not input_embeddings.is_cuda:
                raise RuntimeError(
                    "Packed attention requires CUDA. Use batched inputs for CPU generation."
                )
            block_mask = build_packed_attention_mask(packing)

        rotations = self.rotary_position_embedding(position_ids)
        hidden_states = self.drop(input_embeddings)
        for block in self.blocks:
            hidden_states = block(hidden_states, rotations, block_mask)
        return self.final_norm(hidden_states)
