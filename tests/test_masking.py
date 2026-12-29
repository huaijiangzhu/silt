"""Check timestep masking and the resulting packed model inputs."""

import unittest
from dataclasses import asdict
from unittest.mock import patch

import torch

from silt.config import MixedBlockDiffusionConfig
from silt.data import build_next_token_batch
from silt.data.diffusion.masking import (
    DenoisingBatch,
    build_denoising_batch,
    sample_timestep_mask,
)
from silt.tokenizers import SpecialToken
from tests import make_test_batch


class MaskingTest(unittest.TestCase):
    """Compare the vectorized samplers with small, explicit examples."""

    def test_timestep_mask(self) -> None:
        """Compare against independent Bernoulli draws at each sampled time."""
        batch = make_test_batch([torch.tensor([1, 2]), torch.arange(8)])
        rng = torch.Generator().manual_seed(71)
        expected = torch.Generator().manual_seed(71)
        for _ in range(20):
            mask, weights = sample_timestep_mask(
                batch.packing.sample_offsets.diff(), rng
            )
            t = 1 - torch.rand(2, generator=expected)
            times = torch.cat([t[:1], t[1:].expand(7)])
            torch.testing.assert_close(mask, torch.rand(8, generator=expected) < times)
            torch.testing.assert_close(weights, 1 / times)

    def test_noise_depends_on_batch_index(self) -> None:
        """Replay any batch without consuming the masks of earlier batches."""
        samples = [torch.tensor([1, 260, 261, 262, 2])] * 40

        def draw(index: int) -> DenoisingBatch:
            return build_denoising_batch(
                make_test_batch(samples),
                batch_index=index,
                mask_id=264,
                block_sizes=(1, 4, 8),
                seed=45,
            )

        expected = draw(800)
        earlier = draw(0)
        self.assertFalse(torch.equal(earlier.input_ids, expected.input_ids))
        torch.testing.assert_close(asdict(draw(800)), asdict(expected), rtol=0, atol=0)

    def test_mixed_prediction_slots(self) -> None:
        """Check AR, clean prefix, partially visible block and partial tail together."""
        config = MixedBlockDiffusionConfig(
            n_layer=1,
            n_head=1,
            n_embd=8,
            dropout=0,
            context_length=8,
            training_block_sizes=(1, 4),
            tokens_per_block=4,
        )
        bos, eos = SpecialToken.BOS, SpecialToken.EOS
        mask_id = 264
        batch = build_next_token_batch(
            {
                "a": [torch.tensor([bos, 8, eos])],
                "b": [torch.tensor([bos, 10, 11, 12, 13, eos])],
            }
        )
        # Seed zero gives draws [0.496, 0.768, 0.088] for the
        # first diffusion block. Only the second token remains visible.
        with (
            patch(
                "silt.data.diffusion.masking.sample_block_sizes",
                return_value=torch.tensor([1, 4]),
            ),
            patch(
                "silt.data.diffusion.masking.sample_timesteps",
                return_value=torch.tensor([0.5, 1.0]),
            ),
        ):
            prepared = build_denoising_batch(
                batch,
                batch_index=0,
                mask_id=mask_id,
                seed=0,
                block_sizes=config.training_block_sizes,
            )

        self.assertEqual(prepared.tokens_by_source, {"a": 2, "b": 5})
        self.assertEqual(prepared.num_targets, 7)
        shifted = [bos, 8]
        clean_prefix = [bos, 10, 11, 12]
        noisy = [bos, mask_id, 11, mask_id]
        tail = [mask_id] * 4
        self.assertEqual(
            prepared.input_ids.tolist(), shifted + clean_prefix + noisy + tail
        )
        self.assertEqual(prepared.prediction_slots.tolist(), [0, 1, 7, 9, 10, 11])
        self.assertEqual(prepared.target_ids.tolist(), [8, eos, 10, 12, 13, eos])
        self.assertEqual(prepared.loss_weights.tolist(), [1, 1, 2, 2, 1, 1])
