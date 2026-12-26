"""Full attention for packed training and batched generation."""

import torch
from torch import nn
from torch.nn import functional as F

from silt.config import LanguageModelConfig
from silt.data import SequencePacking


class FullAttention(nn.Module):
    """Attend within a single sample, causally for next-token models."""

    def __init__(self, config: LanguageModelConfig) -> None:
        """Project queries, keys and values together, then mix the heads."""
        super().__init__()
        d = config.n_embd
        self.causal = config.diffusion is None
        self.num_heads = config.n_head
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(
        self, x: torch.Tensor, packing: SequencePacking | None = None
    ) -> torch.Tensor:
        """Apply attention within each row or packed segment."""
        q, k, v = self.qkv(x).view(*x.shape[:-1], 3, self.num_heads, -1).unbind(-3)
        if packing is None:
            y = _sdpa(q, k, v, causal=self.causal)
        elif q.is_cuda:
            from torch.nn.attention.varlen import varlen_attn

            y = varlen_attn(
                q,
                k,
                v,
                cu_seq_q=packing.cu_seqlens,
                cu_seq_k=packing.cu_seqlens,
                max_q=packing.max_seqlen,
                max_k=packing.max_seqlen,
                window_size=(-1, 0) if self.causal else (-1, -1),
            )
        else:
            lengths = packing.cu_seqlens.diff().tolist()
            segments = zip(q.split(lengths), k.split(lengths), v.split(lengths))
            y = torch.cat([_sdpa(*s, causal=self.causal) for s in segments])
        return self.drop(self.proj(y.flatten(-2)))


def _sdpa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool
) -> torch.Tensor:
    """Apply SDPA to one sequence or equal-length rows in token-major layout."""
    output = F.scaled_dot_product_attention(
        q.transpose(-3, -2), k.transpose(-3, -2), v.transpose(-3, -2), is_causal=causal
    )
    return output.transpose(-3, -2)
