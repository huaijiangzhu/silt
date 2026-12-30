import math
import unittest

import torch

from silt.config import ModelConfig
from silt.inference.autoregressive import next_token_logits
from silt.models import FullAttention, LanguageModel
from silt.models.rotary_position_embedding import (
    RotaryPositionEmbedding,
    apply_rope,
)


class RotaryPositionEmbeddingTest(unittest.TestCase):
    """Check rotation angles and shared position lookups."""

    def test_query_key_angles(self) -> None:
        """At position one, rotate the two channel pairs by 1 and 0.01 radians."""
        rotary_position_embedding = RotaryPositionEmbedding(
            head_dim=4, context_length=2, theta=10_000
        )
        queries = (
            torch.tensor([[1.0, 0, 1, 0], [0, 1, 0, 1]])
            .view(1, 1, 2, 4)
            .expand(1, 2, 2, 4)
        )
        rotations = rotary_position_embedding(torch.arange(2))
        rotated = apply_rope(queries, rotations)
        torch.testing.assert_close(rotated[:, 0], queries[:, 0])
        expected = torch.tensor(
            [
                [math.cos(1), math.sin(1), math.cos(0.01), math.sin(0.01)],
                [-math.sin(1), math.cos(1), -math.sin(0.01), math.cos(0.01)],
            ]
        )
        torch.testing.assert_close(rotated[0, 1], expected)
        self.assertIn("rotations", dict(rotary_position_embedding.named_buffers()))
        self.assertFalse(rotary_position_embedding.state_dict())

    def test_attention_rotates_only_queries_and_keys(self) -> None:
        """Identical values must yield identical outputs at every position."""
        config = ModelConfig(n_layer=1, n_head=1, n_embd=4, context_length=3, dropout=0)
        attention = FullAttention(config)
        rotations = RotaryPositionEmbedding(4, 3, theta=10_000)(torch.arange(3))
        inputs = torch.ones(1, 3, 4)
        mask = torch.ones(3, 3, dtype=torch.bool).tril()
        outputs = attention(inputs, rotations, mask)
        torch.testing.assert_close(outputs, outputs[:, :1].expand_as(outputs))

    def test_configured_frequencies(self) -> None:
        """Look up rotations once for all layers using the configured frequency base."""
        config = ModelConfig(
            n_layer=2,
            n_head=2,
            n_embd=8,
            context_length=8,
            dropout=0,
            rope_theta=100,
        )
        restored = ModelConfig.model_validate_json(config.model_dump_json())
        model = LanguageModel(restored, vocab_size=16)
        rotary_position_embedding = model.transformer.rotary_position_embedding
        calls = []
        rotary_position_embedding.register_forward_hook(
            lambda module, args, result: calls.append(result)
        )
        next_token_logits(model, torch.tensor([[1, 4, 5]]))
        self.assertEqual(len(calls), 1)

        # Check the configured angles through the public operation.
        queries = torch.zeros(1, 3, 2, 4)
        queries[..., ::2] = 1
        rotated = apply_rope(queries, calls[0])
        expected = torch.tensor([math.sin(1), math.sin(0.1)])
        torch.testing.assert_close(rotated[0, 1, 0, 1::2], expected)
        with self.assertRaisesRegex(ValueError, "context_length"):
            next_token_logits(model, torch.ones(1, 9, dtype=torch.long))

    def test_packed_positions(self) -> None:
        """Restart angles for each sample and preserve the projection dtype."""
        rotary_position_embedding = RotaryPositionEmbedding(
            head_dim=8, context_length=3, theta=100
        )
        projections = torch.randn(5, 2, 8, dtype=torch.bfloat16)
        rotations = rotary_position_embedding(torch.tensor([0, 1, 2, 0, 1]))
        packed = apply_rope(projections, rotations)
        expected = torch.cat(
            [
                apply_rope(seq, rotary_position_embedding(torch.arange(len(seq))))
                for seq in projections.split([3, 2])
            ]
        )
        torch.testing.assert_close(packed, expected)
        self.assertEqual(packed.dtype, projections.dtype)
