"""Normalization in the shared Transformer."""

import unittest

import torch

from silt.config import AutoregressiveConfig
from silt.models import Transformer


class TransformerTest(unittest.TestCase):
    """Check the residual paths independently of the token embedding and head."""

    def test_pre_norm_and_final_rms_norm(self) -> None:
        """Use nonzero means and small magnitudes to expose centering and epsilon."""
        config = AutoregressiveConfig(
            n_layer=1, n_head=1, n_embd=4, context_length=2, dropout=0
        )
        model = Transformer(config)
        block = model.blocks[0]
        x = torch.tensor([[[0.001, 0.002, 0.003, 0.004], [1.0, -2.0, 3.0, 4.0]]])
        rotations = model.rotary_position_embedding(torch.arange(2))

        def normalize(inputs: torch.Tensor) -> torch.Tensor:
            return inputs * torch.rsqrt(
                inputs.square().mean(dim=-1, keepdim=True) + 1e-5
            )

        hidden = x + block.attn(normalize(x), rotations)
        hidden = hidden + block.mlp(normalize(hidden))
        torch.testing.assert_close(model(x), normalize(hidden))
