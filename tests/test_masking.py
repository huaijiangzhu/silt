"""Check timestep masking and the resulting packed model inputs."""

import unittest
from dataclasses import asdict
from unittest.mock import patch

import torch

from silt.data import build_next_token_batch
from silt.objectives.block_attention import MASK_ID
from silt.objectives.masking import (
    DenoisingBatch,
    build_denoising_batch,
    compute_denoising_loss_weights,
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
            mask = sample_timestep_mask(batch.sample_offsets.diff(), rng)
            t = 1 - torch.rand(2, generator=expected)
            times = torch.cat([t[:1], t[1:].expand(7)])
            torch.testing.assert_close(mask, torch.rand(8, generator=expected) < times)
        self.assertTrue(torch.equal(rng.get_state(), expected.get_state()))

    def test_denoising_loss_weights(self) -> None:
        """Count actual masks per block, including empty blocks and one-token tails."""
        lengths = torch.tensor([3, 2, 4, 1])
        masked = torch.tensor([1, 0, 1, 0, 0, 0, 1, 0, 0, 1], dtype=torch.bool)
        weights = compute_denoising_loss_weights(lengths, masked)
        self.assertEqual(weights.tolist(), [2, 0, 2, 0, 0, 0, 5, 0, 0, 2])

    def test_expected_weight_per_block(self) -> None:
        """Averaging over the uniform count K in [0, L] must restore total weight L."""
        for length in range(1, 9):
            counts = torch.arange(length + 1)
            masks = torch.arange(length) < counts[:, None]
            weights = compute_denoising_loss_weights(
                torch.full_like(counts, length), masks.flatten()
            ).view_as(masks)
            self.assertTrue(torch.isfinite(weights).all())
            self.assertTrue((weights[~masks] == 0).all())
            torch.testing.assert_close(
                weights.sum(1).mean(), torch.tensor(float(length))
            )

    def test_noise_depends_on_batch_index(self) -> None:
        """Replay any batch without consuming the masks of earlier batches."""
        samples = [torch.tensor([1, 260, 261, 262, 2])] * 40

        def draw(index: int) -> DenoisingBatch:
            return build_denoising_batch(
                make_test_batch(samples),
                batch_index=index,
                block_sizes=(1, 4, 8),
                seed=45,
            )

        expected = draw(800)
        earlier = draw(0)
        self.assertFalse(torch.equal(earlier.input_ids, expected.input_ids))
        torch.testing.assert_close(asdict(draw(800)), asdict(expected), rtol=0, atol=0)

    def test_mixed_supervised_token_indices(self) -> None:
        """Check AR, clean prefix, partially visible block and partial tail together."""
        bos, eos = SpecialToken.BOS, SpecialToken.EOS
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
                "silt.objectives.masking.sample_block_sizes",
                return_value=torch.tensor([1, 4]),
            ),
            patch(
                "silt.objectives.masking.sample_timesteps",
                return_value=torch.tensor([0.5, 1.0]),
            ),
        ):
            prepared = build_denoising_batch(
                batch,
                batch_index=0,
                seed=0,
                block_sizes=(1, 4),
            )

        self.assertEqual(prepared.tokens_by_source, {"a": 2, "b": 5})
        self.assertEqual(prepared.num_targets, 7)
        shifted = [bos, 8]
        clean_prefix = [bos, 10, 11, 12]
        noisy = [bos, MASK_ID, 11, MASK_ID]
        tail = [MASK_ID] * 4
        self.assertEqual(
            prepared.input_ids.tolist(), shifted + clean_prefix + noisy + tail
        )
        self.assertEqual(
            prepared.supervised_token_indices.tolist(), [0, 1, 7, 9, 10, 11]
        )
        self.assertEqual(prepared.target_ids.tolist(), [8, eos, 10, 12, 13, eos])
        self.assertEqual(prepared.loss_weights.tolist(), [1, 1, 2, 2, 1.5, 1.5])
