import math
import unittest

import torch

from silt.config import AutoregressiveConfig
from silt.models import AutoregressiveModel
from silt.models.attention import RotaryEmbedding, apply_rotary_embedding


class RotaryEmbeddingTest(unittest.TestCase):
    """Check rotation angles and shared position lookups."""

    def test_query_key_angles(self) -> None:
        """At position one, rotate the two channel pairs by 1 and 0.01 radians."""
        rotary = RotaryEmbedding(head_dim=4, context_length=2, theta=10_000)
        projections = (
            torch.tensor([[1.0, 0, 1, 0], [0, 1, 0, 1], [1, 2, 3, 4]])
            .view(1, 1, 3, 1, 4)
            .expand(1, 2, 3, 1, 4)
        )
        cos, sin = rotary(torch.arange(2))
        rotated = apply_rotary_embedding(projections, cos, sin)
        torch.testing.assert_close(rotated[:, 0], projections[:, 0])
        torch.testing.assert_close(rotated[:, :, 2], projections[:, :, 2])
        expected = torch.tensor(
            [
                [math.cos(1), math.sin(1), math.cos(0.01), math.sin(0.01)],
                [-math.sin(1), math.cos(1), -math.sin(0.01), math.cos(0.01)],
            ]
        )
        torch.testing.assert_close(rotated[0, 1, :2, 0], expected)
        self.assertFalse(rotary.state_dict())

    def test_configured_frequencies(self) -> None:
        """Look up rotations once for all layers using the configured frequency base."""
        config = AutoregressiveConfig(
            n_layer=2,
            n_head=2,
            n_embd=8,
            context_length=8,
            dropout=0,
            rope_theta=100,
        )
        restored = AutoregressiveConfig.model_validate_json(config.model_dump_json())
        model = AutoregressiveModel(restored, vocab_size=16)
        expected = torch.tensor([math.sin(1), math.sin(0.1)])
        rotary = model.transformer.rotary_embedding
        torch.testing.assert_close(rotary.sin[1, 0, 0], expected)
        calls = []
        rotary.register_forward_hook(lambda module, args, result: calls.append(args[0]))
        model(torch.tensor([[1, 4, 5]]))
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(calls[0], torch.arange(3))
        with self.assertRaisesRegex(ValueError, "context_length"):
            model(torch.ones(1, 9, dtype=torch.long))

    def test_packed_positions(self) -> None:
        """Restart angles for each sample and preserve the projection dtype."""
        rotary = RotaryEmbedding(head_dim=8, context_length=3, theta=100)
        projections = torch.randn(5, 3, 2, 8, dtype=torch.bfloat16)
        cos, sin = rotary(torch.tensor([0, 1, 2, 0, 1]))
        packed = apply_rotary_embedding(projections, cos, sin)
        expected = torch.cat(
            [
                apply_rotary_embedding(seq, *rotary(torch.arange(len(seq))))
                for seq in projections.split([3, 2])
            ]
        )
        torch.testing.assert_close(packed, expected)
        self.assertEqual(packed.dtype, projections.dtype)
