"""Initialize shared language model components in a reproducible order."""

import torch
from torch import nn

from silt.models.transformer import Transformer


def initialize_weights(token_embedding: nn.Embedding, transformer: Transformer) -> None:
    """Initialize embeddings and projections, scaling residuals by stack depth."""
    nn.init.normal_(token_embedding.weight, std=0.02)
    for parameter in transformer.parameters():
        if parameter.ndim == 2:
            nn.init.normal_(parameter, std=0.02)
    for block in transformer.blocks:
        for projection in (block.attn.proj, block.mlp[2]):
            nn.init.normal_(
                projection.weight, std=0.02 / (2 * len(transformer.blocks)) ** 0.5
            )


def build_lm_head(
    token_embedding: nn.Embedding, *, tie_word_embeddings: bool
) -> nn.Linear:
    """Keep the same dropout RNG stream for tied and independent projections."""
    with torch.random.fork_rng(devices=[]):
        head = nn.Linear(
            token_embedding.embedding_dim, token_embedding.num_embeddings, bias=False
        )
        if tie_word_embeddings:
            head.weight = token_embedding.weight
        else:
            nn.init.normal_(head.weight, std=0.02)
    return head
