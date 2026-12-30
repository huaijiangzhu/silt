"""Check timestep masking and the resulting packed model inputs."""

import unittest
from dataclasses import asdict
from unittest.mock import patch

import torch
from torch.nn import functional as F

from silt.config import MaskedBlockDenoisingConfig, ModelConfig
from silt.data import build_next_token_batch
from silt.models import LanguageModel
from silt.objectives import MaskedBlockDenoising
from silt.objectives.block_attention import MASK_ID
from silt.objectives.masking import (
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
        """Replay a task without mutating the batch or advancing the model RNG."""
        batch = make_test_batch([torch.tensor([1, 260, 261, 262, 2])] * 40)
        original = asdict(batch)
        config = ModelConfig(
            n_layer=1, n_head=1, n_embd=16, context_length=8, dropout=0
        )
        objective = MaskedBlockDenoising(
            LanguageModel(config, vocab_size=264),
            MaskedBlockDenoisingConfig(block_sizes=(1, 4, 8), noise_seed=45),
        )
        before = torch.get_rng_state()
        with patch.object(
            objective,
            "encode_blocks",
            side_effect=lambda blocks: torch.zeros(
                len(blocks.input_ids), config.n_embd
            ),
        ) as encode:
            first = objective(batch, batch_index=800)
            objective(batch, batch_index=0)
            replay = objective(batch, batch_index=800)

        expected, earlier, repeated = [
            call.args[0].input_ids for call in encode.call_args_list
        ]
        self.assertFalse(torch.equal(earlier, expected))
        torch.testing.assert_close(repeated, expected, rtol=0, atol=0)
        torch.testing.assert_close(first, replay, rtol=0, atol=0)
        torch.testing.assert_close(asdict(batch), original, rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), before)

    def test_mixed_targets_and_loss(self) -> None:
        """Compare the objective against two AR targets and two partially filled blocks."""
        bos, eos = SpecialToken.BOS, SpecialToken.EOS
        batch = build_next_token_batch(
            {
                "a": [torch.tensor([bos, 8, eos])],
                "b": [torch.tensor([bos, 10, 11, 12, 13, eos])],
            }
        )
        config = ModelConfig(
            n_layer=1, n_head=1, n_embd=16, context_length=8, dropout=0
        )
        model = LanguageModel(config, vocab_size=16)
        objective = MaskedBlockDenoising(
            model, MaskedBlockDenoisingConfig(block_sizes=(1, 4), noise_seed=0)
        )
        # Give every input a different hidden state so selecting a clean copy
        # in place of its masked counterpart changes both the loss and gradient.
        hidden = torch.eye(14, 16, requires_grad=True)
        with (
            patch(
                "silt.objectives.masked_block_denoising.sample_block_sizes",
                return_value=torch.tensor([1, 4]),
            ),
            patch(
                "silt.objectives.masking.sample_timesteps",
                return_value=torch.tensor([0.5, 1.0]),
            ),
            patch.object(objective, "encode_blocks", return_value=hidden) as encode,
        ):
            actual = objective(batch, batch_index=0)
        self.assertEqual(batch.tokens_by_source, {"a": 2, "b": 5})
        self.assertEqual(batch.num_targets, 7)
        shifted = [bos, 8]
        clean_prefix = [bos, 10, 11, 12]
        noisy = [bos, MASK_ID, 11, MASK_ID]
        tail = [MASK_ID] * 4
        self.assertEqual(
            encode.call_args.args[0].input_ids.tolist(),
            shifted + clean_prefix + noisy + tail,
        )
        logits = model.lm_head(hidden)
        expected = F.cross_entropy(logits[:2], torch.tensor([8, eos]), reduction="sum")
        expected += 4 * F.cross_entropy(logits[[7, 9]], torch.tensor([10, 12]))
        expected += 3 * F.cross_entropy(logits[10:12], torch.tensor([13, eos]))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, hidden), torch.autograd.grad(expected, hidden)
        )
