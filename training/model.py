"""Small character-level language model. Packed training and dense generation."""

from collections.abc import Callable
from functools import partial

import torch
from config import LanguageModelConfig
from dataloader import PackedBatch
from torch import nn
from torch.nn import functional as F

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


class TransformerBlock(nn.Module):
    """Combine pre-normalized attention and feed-forward residuals."""

    def __init__(self, config: LanguageModelConfig) -> None:
        """Build the two residual branches with separate layer norms."""
        super().__init__()
        d = config.n_embd
        self.ln1 = nn.LayerNorm(d, bias=False)
        self.ln2 = nn.LayerNorm(d, bias=False)
        self.attn = FullAttention(config)
        self.mlp = nn.Sequential(
            nn.Linear(d, d * 4, bias=False),
            nn.GELU(),
            nn.Linear(4 * d, d, bias=False),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor, attend: AttentionFn) -> torch.Tensor:
        """Apply both residual updates."""
        x = x + self.attn(self.ln1(x), attend)
        return x + self.mlp(self.ln2(x))


class LanguageModel(nn.Module):
    """Predict the next character with shared input and output weights."""

    def __init__(self, config: LanguageModelConfig) -> None:
        """Initialize embeddings and scale residual projections by depth."""
        super().__init__()
        d = config.n_embd
        self.token = nn.Embedding(config.vocab_size, d)
        self.pos = nn.Embedding(config.context_length, d)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.n_layer)
        )
        self.norm = nn.LayerNorm(d, bias=False)
        for p in self.parameters():
            if p.ndim == 2:
                nn.init.normal_(p, std=0.02)
        for b in self.blocks:
            for p in (b.attn.proj.weight, b.mlp[2].weight):
                nn.init.normal_(p, std=0.02 / (2 * config.n_layer) ** 0.5)

    def forward(self, batch: PackedBatch) -> torch.Tensor:
        """Predict every packed target for training and validation."""
        attend = partial(packed_attention, batch)
        hidden = self._hidden_states(batch.input_ids, batch.position_ids, attend)
        return F.linear(hidden, self.token.weight)

    def next_token_logits(self, prefixes: torch.Tensor) -> torch.Tensor:
        """Generate from equal-length prefixes, projecting only the final position."""
        hidden = self._dense_hidden_states(prefixes)
        return F.linear(hidden[:, -1], self.token.weight)

    def forward_dense(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return all positions for the padded SDPA benchmark and parity tests."""
        hidden = self._dense_hidden_states(input_ids)
        return F.linear(hidden, self.token.weight)

    def _dense_hidden_states(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Use shared positions and batched causal SDPA for rectangular inputs."""
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        return self._hidden_states(input_ids, positions, causal_attention)

    def _hidden_states(
        self, input_ids: torch.Tensor, positions: torch.Tensor, attend: AttentionFn
    ) -> torch.Tensor:
        """Run the shared decoder with the chosen attention function."""
        hidden = self.drop(self.token(input_ids) + self.pos(positions))
        for block in self.blocks:
            hidden = block(hidden, attend)
        return self.norm(hidden)
