"""Causal attention for packed training and dense generation."""

from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from silt.config import LanguageModelConfig
from silt.data import PackedBatch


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

    def forward(
        self, x: torch.Tensor, layout: PackedBatch | Literal["dense"]
    ) -> torch.Tensor:
        """Apply causal attention within each row or packed segment."""
        q, k, v = self.qkv(x).view(*x.shape[:-1], 3, self.num_heads, -1).unbind(-3)
        if layout == "dense":
            y = _causal_sdpa(q, k, v)
        elif q.is_cuda:
            from torch.nn.attention.varlen import varlen_attn

            y = varlen_attn(
                q,
                k,
                v,
                cu_seq_q=layout.cu_seqlens,
                cu_seq_k=layout.cu_seqlens,
                max_q=layout.max_seqlen,
                max_k=layout.max_seqlen,
                window_size=(-1, 0),
            )
        else:
            lengths = layout.cu_seqlens.diff().tolist()
            segments = zip(q.split(lengths), k.split(lengths), v.split(lengths))
            y = torch.cat([_causal_sdpa(*segment) for segment in segments])
        return self.drop(self.proj(y.flatten(-2)))


def _causal_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Apply SDPA to one sequence or a dense batch in token-major layout."""
    output = F.scaled_dot_product_attention(
        q.transpose(-3, -2), k.transpose(-3, -2), v.transpose(-3, -2), is_causal=True
    )
    return output.transpose(-3, -2)
