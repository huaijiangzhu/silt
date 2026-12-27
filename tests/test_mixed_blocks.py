"""Check uniform training widths against causal and independent reference passes."""

import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from pydantic import ValidationError
from torch.nn import functional as F

from silt.config import AutoregressiveConfig, MixedBlockDiffusionConfig, TrainingConfig
from silt.data import collate_packed_batch
from silt.data.diffusion.blocks import pack_mixed_blocks, sample_block_sizes
from silt.diffusion import denoising_loss
from silt.inference.diffusion import denoise
from silt.models import AutoregressiveModel, DiffusionModel


def config(width: int = 4) -> MixedBlockDiffusionConfig:
    """Use two layers to detect indirect leaks through shared clean states."""
    return MixedBlockDiffusionConfig(
        n_layer=2,
        n_head=2,
        n_embd=16,
        dropout=0,
        context_length=16,
        tokens_per_block=width,
        training_block_sizes=(1, 4, 8),
    )


class MixedBlocksTest(unittest.TestCase):
    """Test both prediction tasks in one packed forward."""

    def test_sampling(self) -> None:
        """The seed reproduces independent draws and malformed choices fail early."""
        path = (
            Path(__file__).resolve().parents[1] / "configs/mixed_block_diffusion.json"
        )
        preset = TrainingConfig.model_validate_json(path.read_text())
        self.assertEqual(preset.model.training_block_sizes, (1, 4, 8))
        draws = sample_block_sizes(30000, (1, 4, 8), torch.Generator().manual_seed(1))
        for width in (1, 4, 8):
            self.assertLess(abs(int((draws == width).sum()) - 10000), 400)
        with self.assertRaises(ValidationError):
            config(width=1)
        for invalid in ((), (4, 4), (1, 0, 4), (1, 4, 7), (1, 8), (True, 4)):
            with self.assertRaises(ValidationError):
                MixedBlockDiffusionConfig.model_validate(
                    {**config().model_dump(), "training_block_sizes": invalid}
                )

    def test_mixed_logits_and_gradients(self) -> None:
        """Match AR next-token logits and each diffusion block with its real prefix."""
        model = DiffusionModel(config(), vocab_size=264).double()
        samples = [
            torch.tensor([1, 260, 261, 2]),
            torch.tensor([1, 262, 261, 260, 263, 2]),
            torch.tensor([260] + [261, 263, 260] * 5 + [2]),
            torch.tensor([1, 2]),
        ]
        widths = torch.tensor([1, 4, 8, 8])
        batch = collate_packed_batch(samples)
        blocks = pack_mixed_blocks(batch, widths, model.mask_id)
        self.assertEqual(blocks.diffusion_lengths.tolist(), [4, 1, 8, 8, 1])
        scores = torch.arange(len(batch.target_ids)) % 2 == 0
        scores |= blocks.autoregressive
        blocks.input_ids[blocks.target_slots[~scores]] = batch.target_ids[~scores]
        logits = model(blocks.input_ids, packing=blocks.packing)[blocks.target_slots]

        ar = AutoregressiveModel(
            AutoregressiveConfig(
                n_layer=2, n_head=2, n_embd=16, dropout=0, context_length=16
            ),
            vocab_size=264,
        ).double()
        ar.transformer.load_state_dict(model.transformer.state_dict())
        ar.token_embedding.load_state_dict(model.token_embedding.state_dict())
        torch.testing.assert_close(logits[:3], ar(samples[0][None, :-1])[0])

        reference = []
        start = len(samples[0]) - 1
        for sample, width in zip(samples[1:], widths.tolist()[1:]):
            reference_model = DiffusionModel(config(width), vocab_size=264).double()
            reference_model.load_state_dict(
                model.state_dict(keep_vars=True), assign=True
            )
            for offset in range(0, len(sample) - 1, width):
                n = min(width, len(sample) - 1 - offset)
                suffix = torch.full((width,), model.mask_id)
                suffix[:n] = blocks.input_ids[blocks.target_slots[start : start + n]]
                canvas = torch.cat((sample[: offset + 1], suffix))
                reference.append(
                    reference_model(canvas[None])[0, offset + 1 : offset + 1 + n]
                )
                start += n
        expected = torch.cat(reference)
        torch.testing.assert_close(logits[3:], expected)
        weights = torch.randn_like(expected)
        params = tuple(model.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(logits[3:], params, weights),
            torch.autograd.grad(expected, params, weights),
        )

    def test_ar_scores_every_target(self) -> None:
        """Use shifted clean inputs even for a continuation and an EOS-only tail."""
        model = DiffusionModel(config(), vocab_size=264)
        samples = [torch.tensor([260, 261, 262, 2]), torch.tensor([1, 2])]
        batch = collate_packed_batch(samples)
        blocks = pack_mixed_blocks(batch, torch.ones(2, dtype=torch.long), 264)
        self.assertEqual(blocks.input_ids.tolist(), [260, 261, 262, 1])
        expected = F.cross_entropy(
            model(blocks.input_ids, packing=blocks.packing),
            batch.target_ids,
            reduction="sum",
        )
        rng = torch.Generator()
        before = rng.get_state()
        with patch(
            "silt.data.diffusion.masking.sample_block_sizes",
            return_value=torch.tensor([1, 1]),
        ):
            actual = denoising_loss(model, batch, rng)
        torch.testing.assert_close(rng.get_state(), before)
        torch.testing.assert_close(actual, expected)

    def test_mixed_objective(self) -> None:
        """EOS is a real target, a padded suffix contributes no loss, and AR stays clean."""
        model = DiffusionModel(config(), vocab_size=264).train()
        batch = collate_packed_batch(
            [
                torch.tensor([1, 260, 2]),
                torch.tensor([1, 261, 262, 263, 260, 2]),
                torch.tensor([1, 261, 2]),
            ]
        )
        with torch.no_grad():
            model.lm_head.weight.zero_()
        with (
            patch(
                "silt.data.diffusion.masking.sample_block_sizes",
                return_value=torch.tensor([1, 4, 8]),
            ),
            patch(
                "silt.data.diffusion.masking.sample_timesteps",
                return_value=torch.ones(3),
            ) as draw,
        ):
            value = denoising_loss(model, batch, torch.Generator())
        self.assertEqual(draw.call_args.args[0], 3)
        torch.testing.assert_close(value, 9 * torch.tensor(264.0).log())

    def test_mixed_loss_and_gradients(self) -> None:
        """Compare a mixed batch with individual block and next-token predictions."""
        model = DiffusionModel(config(), vocab_size=264).double()
        sample = torch.tensor([1, 260, 261, 262, 263, 2])
        ar_sample = torch.tensor([1, 260, 2])
        batch = collate_packed_batch([sample, ar_sample, torch.tensor([1, 2])])
        with (
            patch(
                "silt.data.diffusion.masking.sample_block_sizes",
                return_value=torch.tensor([4, 1, 4]),
            ),
            patch(
                "silt.data.diffusion.masking.sample_timesteps",
                return_value=torch.tensor([0.5, 1.0, 1e-6]),
            ),
        ):
            actual = denoising_loss(model, batch, torch.Generator().manual_seed(0))

        # The first block reveals only 261. Its three masked targets have
        # weight two. The following EOS has weight one. The final sample
        # has no masks, even though it too consists of just an EOS target.
        first = model(torch.tensor([[1, 264, 261, 264, 264]]))[0, [1, 3, 4]]
        tail = model(torch.tensor([[1, 260, 261, 262, 263, 264, 264, 264, 264]]))[
            0, 5:6
        ]
        expected = 2 * F.cross_entropy(first, sample[[1, 3, 4]], reduction="sum")
        expected += F.cross_entropy(tail, sample[-1:])
        for position in range(1, len(ar_sample)):
            logits = model(ar_sample[None, :position])[:, -1]
            expected += F.cross_entropy(logits, ar_sample[position : position + 1])
        torch.testing.assert_close(actual, expected)
        parameters = tuple(model.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(actual, parameters),
            torch.autograd.grad(expected, parameters),
        )

    def test_generation_width(self) -> None:
        """Only training samples widths. Generation keeps BOS outside its output."""
        model = DiffusionModel(config(), vocab_size=264).eval()
        batch = collate_packed_batch([torch.tensor([1, 260, 261, 2])])
        with patch("silt.data.diffusion.masking.sample_block_sizes") as draw:
            loss = denoising_loss(model, batch, torch.Generator())
            draw.assert_not_called()
        self.assertTrue(torch.isfinite(loss))
        sizes = []
        model.transformer.register_forward_pre_hook(
            lambda module, args: sizes.append(args[0].shape[1])
        )
        ids = denoise(model, 2, 1.0)
        self.assertEqual(sizes[0], 5)
        self.assertEqual(ids.shape[1], sizes[-1] - 1)
        self.assertFalse((ids == 1).any())
