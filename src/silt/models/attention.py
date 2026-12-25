"""Causal attention for packed training and dense generation."""

from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F

from silt.config import LanguageModelConfig
from silt.data import PackedBatch

type AttentionFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


class FullAttention(nn.Module):
    """Apply causal multi-head attention to the full prefix."""

    def __init__(self, config: LanguageModelConfig) -> None:
        """Project queries, keys and values together, then mix the heads."""
        super().__init__()
        d = config.n_embd
        self.num_heads = config.n_head
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, attend: AttentionFn) -> torch.Tensor:
        """Project and merge heads using the attention function selected by the caller."""
        q, k, v = self.qkv(x).view(*x.shape[:-1], 3, self.num_heads, -1).unbind(-3)
        y = attend(q, k, v)
        return self.drop(self.proj(y.flatten(-2)))


def packed_attention(
    batch: PackedBatch, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """Isolate packed samples on CUDA and in the CPU/MPS reference implementation."""
    if q.is_cuda:
        from torch.nn.attention.varlen import varlen_attn

        return varlen_attn(
            q,
            k,
            v,
            cu_seq_q=batch.cu_seqlens,
            cu_seq_k=batch.cu_seqlens,
            max_q=batch.max_seqlen,
            max_k=batch.max_seqlen,
            window_size=(-1, 0),
        )
    # Portable reference for small CPU/MPS tests. No global T x T mask.
    lengths = batch.cu_seqlens.diff().tolist()
    segments = zip(q.split(lengths), k.split(lengths), v.split(lengths))
    return torch.cat([causal_attention(*segment) for segment in segments])


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Apply SDPA to one sequence or a dense batch in token-major layout."""
    output = F.scaled_dot_product_attention(
        q.transpose(-3, -2), k.transpose(-3, -2), v.transpose(-3, -2), is_causal=True
    )
    return output.transpose(-3, -2)
