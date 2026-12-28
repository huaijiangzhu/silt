"""Mask sharing and normalization in the shared Transformer."""

import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from silt.config import AutoregressiveConfig, MixedBlockDiffusionConfig
from silt.models import Transformer


class TransformerTest(unittest.TestCase):
    """Check the residual paths independently of the token embedding and head."""

    def test_shared_batched_attention_mask(self) -> None:
        """Check BOS in block zero, a partial last block and reuse across layers."""
        settings = {
            "n_layer": 2,
            "n_head": 2,
            "n_embd": 32,
            "context_length": 8,
            "dropout": 0,
        }
        ar = AutoregressiveConfig(**settings)
        diffusion = MixedBlockDiffusionConfig(
            **settings, tokens_per_block=2, training_block_sizes=(1, 2)
        )
        for config, visible_counts in (
            (ar, [1, 2, 3, 4, 5]),
            (diffusion, [2, 2, 4, 4, 5]),
        ):
            with self.subTest(model=config.type):
                transformer = Transformer(config)
                with patch.object(
                    F,
                    "scaled_dot_product_attention",
                    wraps=F.scaled_dot_product_attention,
                ) as attention:
                    transformer(torch.randn(2, 5, config.n_embd))
                masks = [call.kwargs["attn_mask"] for call in attention.call_args_list]
                self.assertEqual(len(masks), 2)
                self.assertIs(masks[0], masks[1])
                expected = torch.arange(5) < torch.tensor(visible_counts)[:, None]
                torch.testing.assert_close(masks[0], expected)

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

        mask = torch.ones(2, 2, dtype=torch.bool).tril()
        hidden = x + block.attn(normalize(x), rotations, mask)
        hidden = hidden + block.mlp(normalize(hidden))
        torch.testing.assert_close(model(x), normalize(hidden))
