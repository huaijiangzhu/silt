"""Full attention for packed training and batched generation."""

import torch
from torch import nn
from torch.nn import functional as F

from silt.config import BlockDiffusionConfig, ModelConfig
from silt.data import SequencePacking
from silt.data.blocks import BlockPacking


class FullAttention(nn.Module):
    """Attend within a single sample, causally for next-token models."""

    def __init__(self, config: ModelConfig, *, causal: bool) -> None:
        """Project queries, keys and values together, then mix the heads."""
        super().__init__()
        width = config.n_embd
        self.causal = causal
        self.tokens_per_block = (
            config.tokens_per_block
            if isinstance(config, BlockDiffusionConfig)
            else None
        )
        self.num_heads = config.n_head
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(
        self, x: torch.Tensor, packing: SequencePacking | None = None
    ) -> torch.Tensor:
        """Apply attention within each row or packed segment."""
        projections = self.qkv(x).view(*x.shape[:-1], 3, self.num_heads, -1)
        if packing is None:
            attended = self._attend_to_sequences(projections)
        elif isinstance(packing, BlockPacking):
            attended = self._attend_to_blocks(projections, packing)
        elif self.tokens_per_block is not None:
            raise ValueError("Block diffusion requires block packing for flat inputs")
        else:
            attended = self._attend_to_packed_sequences(projections, packing)
        return self.drop(self.proj(attended.flatten(-2)))

    def _attend_to_sequences(self, projections: torch.Tensor) -> torch.Tensor:
        """Attend to one sequence or a batch of equal-length sequences."""
        # [..., positions, 3, heads, width] -> [..., heads, 3, positions, width]
        query, key, value = projections.transpose(-4, -2).unbind(-3)
        allowed = None
        if self.tokens_per_block is not None:
            blocks = (
                torch.arange(query.size(-2), device=query.device)
                // self.tokens_per_block
            )
            allowed = blocks[:, None] >= blocks[None, :]
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=allowed, is_causal=self.causal
        )
        return attended.transpose(-3, -2)

    def _attend_to_packed_sequences(
        self, projections: torch.Tensor, packing: SequencePacking
    ) -> torch.Tensor:
        """Keep samples isolated within a flat stream of variable-length sequences."""
        if projections.is_cuda:
            from torch.nn.attention.varlen import varlen_attn

            query, key, value = projections.unbind(-3)
            return varlen_attn(
                query,
                key,
                value,
                cu_seq_q=packing.cu_seqlens,
                cu_seq_k=packing.cu_seqlens,
                max_q=packing.max_seqlen,
                max_k=packing.max_seqlen,
                window_size=(-1, 0) if self.causal else (-1, -1),
            )

        lengths = packing.cu_seqlens.diff().tolist()
        sequences = projections.split(lengths)
        return torch.cat(
            [self._attend_to_sequences(sequence) for sequence in sequences]
        )

    def _attend_to_blocks(
        self, projections: torch.Tensor, packing: BlockPacking
    ) -> torch.Tensor:
        """Reuse clean projections across all later queries from the same sample."""
        query = projections[:, 0]
        key_values = projections[:, 1:].index_select(0, packing.key_indices)
        if projections.is_cuda:
            from torch.nn.attention.varlen import varlen_attn

            key, value = key_values.unbind(1)
            return varlen_attn(
                query,
                key,
                value,
                cu_seq_q=packing.cu_seqlens,
                cu_seq_k=packing.key_offsets,
                max_q=packing.max_seqlen,
                max_k=packing.max_key_length,
                window_size=(-1, -1),
            )

        lengths = packing.key_offsets.diff()
        padded = nn.utils.rnn.pad_sequence(
            key_values.split(lengths.tolist()), batch_first=True
        )
        key, value = padded.unbind(2)
        queries = query.unflatten(0, (-1, packing.max_seqlen))
        valid = torch.arange(padded.size(1), device=query.device) < lengths[:, None]
        attended = F.scaled_dot_product_attention(
            queries.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=valid[:, None, None, :],
        )
        return attended.transpose(1, 2).flatten(0, 1)
