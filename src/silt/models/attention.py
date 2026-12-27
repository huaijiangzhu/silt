"""Full attention for packed training and batched generation."""

from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F

from silt.config import AutoregressiveConfig, ModelSettings
from silt.data import SequencePacking
from silt.data.diffusion import BlockPacking
from silt.models.rotary_position_embedding import apply_rope


class FullAttention(nn.Module):
    """Attend within a single sample, causally for next-token models."""

    def __init__(self, config: ModelSettings) -> None:
        """Project queries, keys and values together, then mix the heads."""
        super().__init__()
        width = config.n_embd
        self.tokens_per_block = (
            1 if isinstance(config, AutoregressiveConfig) else config.tokens_per_block
        )
        self.causal = self.tokens_per_block == 1
        self.num_heads = config.n_head
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        rotations: torch.Tensor,
        packing: SequencePacking | None = None,
    ) -> torch.Tensor:
        """Apply attention within each row or packed segment."""
        qkv = self.qkv(x).view(*x.shape[:-1], 3, self.num_heads, -1)
        query, key, value = qkv.unbind(-3)
        query = apply_rope(query, rotations)
        key = apply_rope(key, rotations)
        if packing is None:
            attended = self._attend_to_sequences(query, key, value)
        elif isinstance(packing, BlockPacking):
            attended = self._attend_to_blocks(query, key, value, packing)
        elif not self.causal:
            raise ValueError("Block diffusion requires block packing for flat inputs")
        else:
            attended = self._attend_to_packed_sequences(query, key, value, packing)
        return self.drop(self.proj(attended.flatten(-2)))

    def _attend_to_sequences(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        """Attend to one sequence or a batch of equal-length sequences."""
        allowed = None
        if not self.causal:
            positions = torch.arange(query.size(-3), device=query.device)
            # BOS at position zero occupies its own block before block zero.
            blocks = (positions - 1) // self.tokens_per_block
            allowed = blocks[:, None] >= blocks[None, :]
        attended = F.scaled_dot_product_attention(
            query.transpose(-3, -2),
            key.transpose(-3, -2),
            value.transpose(-3, -2),
            attn_mask=allowed,
            is_causal=self.causal,
        )
        return attended.transpose(-3, -2)

    def _attend_to_packed_sequences(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        packing: SequencePacking,
    ) -> torch.Tensor:
        """Keep samples isolated within a flat stream of variable-length sequences."""
        if query.is_cuda:
            from torch.nn.attention.varlen import varlen_attn

            return varlen_attn(
                query,
                key,
                value,
                cu_seq_q=packing.cu_seqlens,
                cu_seq_k=packing.cu_seqlens,
                max_q=packing.max_seqlen,
                max_k=packing.max_seqlen,
                window_size=(-1, 0),
            )

        return torch.cat(
            [
                self._attend_to_sequences(
                    query[start:end], key[start:end], value[start:end]
                )
                for start, end in pairwise(packing.cu_seqlens.tolist())
            ]
        )

    def _attend_to_blocks(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        packing: BlockPacking,
    ) -> torch.Tensor:
        """Reuse clean projections across all later queries from the same sample."""
        key_values = torch.stack((key, value), dim=1).index_select(
            0, packing.key_indices
        )
        if query.is_cuda:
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
        query_lengths = packing.cu_seqlens.diff()
        queries = nn.utils.rnn.pad_sequence(
            query.split(query_lengths.tolist()), batch_first=True
        )
        valid = torch.arange(padded.size(1), device=query.device) < lengths[:, None]
        attended = F.scaled_dot_product_attention(
            queries.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=valid[:, None, None, :],
        )
        real = (
            torch.arange(queries.size(1), device=query.device) < query_lengths[:, None]
        )
        return attended.transpose(1, 2)[real]
