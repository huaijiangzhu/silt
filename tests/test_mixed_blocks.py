"""Check uniform training widths against causal and independent reference passes."""

import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from pydantic import ValidationError
from torch.nn import functional as F

from silt.config import AutoregressiveConfig, MixedBlockDiffusionConfig, TrainingConfig
from silt.data import collate_packed_batch
from silt.data.diffusion import prepare_denoising_batch
from silt.data.diffusion.blocks import pack_mixed_blocks, sample_block_sizes
from silt.diffusion import denoising_loss
from silt.inference.diffusion import denoise
from silt.models import AutoregressiveModel, DiffusionModel
from tests import requires_cuda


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

    def test_visible_keys(self) -> None:
        """Mix two AR queries with [BOS, A, A′, B′] from a different sample."""
        batch = collate_packed_batch(
            [torch.tensor([1, 5, 2]), torch.tensor([1, 4, 5, 6, 7, 2])]
        )
        blocks = pack_mixed_blocks(batch, torch.tensor([1, 4]), 264)
        packing = blocks.packing
        self.assertEqual(packing.cu_seqlens.tolist(), [0, 1, 2, 3, 7, 11, 15])
        self.assertEqual(
            packing.position_ids.tolist(), [0, 1, 0, 1, 2, 3, 4, 1, 2, 3, 4, 5, 6, 7, 8]
        )
        key = torch.arange(15.0).view(15, 1, 1).requires_grad_()
        value = key.detach() + 100
        packed = packing.pack_key_values(key, value)
        # A′ sees BOS and itself. B′ sees BOS, clean A and itself.
        visible = [
            [0],
            [0, 1],
            [2],
            [2, 3, 4, 5, 6],
            [2, 7, 8, 9, 10],
            [2, 3, 4, 5, 6, 11, 12, 13, 14],
        ]
        self.assertEqual(packed.offsets.dtype, torch.int32)
        self.assertEqual(packed.max_length, 9)
        spans = packed.key.flatten().split(packed.offsets.diff().tolist())
        self.assertEqual([span.tolist() for span in spans], visible)
        torch.testing.assert_close(packed.value, packed.key + 100)
        packed.key.sum().backward()
        self.assertEqual(
            key.grad.flatten().tolist(), [2, 1, 4, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1]
        )

    @requires_cuda
    def test_mixed_logits_and_gradients(self) -> None:
        """Match AR next-token logits and each diffusion block with its real prefix."""
        model = DiffusionModel(config(), vocab_size=264).cuda()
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
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(blocks.input_ids.cuda(), packing=blocks.packing.to("cuda"))[
                blocks.target_slots
            ].float()

        ar = AutoregressiveModel(
            AutoregressiveConfig(
                n_layer=2, n_head=2, n_embd=16, dropout=0, context_length=16
            ),
            vocab_size=264,
        ).cuda()
        ar.transformer.load_state_dict(model.transformer.state_dict())
        ar.token_embedding.load_state_dict(model.token_embedding.state_dict())
        torch.testing.assert_close(
            logits[:3], ar(samples[0][None, :-1].cuda())[0], atol=0.02, rtol=0.05
        )

        reference = []
        start = len(samples[0]) - 1
        for sample, width in zip(samples[1:], widths.tolist()[1:]):
            reference_model = DiffusionModel(config(width), vocab_size=264).cuda()
            reference_model.load_state_dict(
                model.state_dict(keep_vars=True), assign=True
            )
            for offset in range(0, len(sample) - 1, width):
                n = min(width, len(sample) - 1 - offset)
                suffix = torch.full((width,), model.mask_id)
                suffix[:n] = blocks.input_ids[blocks.target_slots[start : start + n]]
                canvas = torch.cat((sample[: offset + 1], suffix))
                reference.append(
                    reference_model(canvas[None].cuda())[0, offset + 1 : offset + 1 + n]
                )
                start += n
        expected = torch.cat(reference)
        torch.testing.assert_close(logits[3:], expected, atol=0.02, rtol=0.05)
        weights = torch.randn_like(expected) / expected.numel() ** 0.5
        params = tuple(model.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(logits[3:], params, weights),
            torch.autograd.grad(expected, params, weights),
            atol=0.02,
            rtol=0.05,
        )

    def test_ar_scores_every_target(self) -> None:
        """Use shifted clean inputs even for a continuation and an EOS-only tail."""
        model = DiffusionModel(config(), vocab_size=264)
        samples = [torch.tensor([260, 261, 262, 2]), torch.tensor([1, 2])]
        batch = collate_packed_batch(samples)
        rng = torch.Generator()
        before = rng.get_state()
        with patch(
            "silt.data.diffusion.masking.sample_block_sizes",
            return_value=torch.tensor([1, 1]),
        ):
            prepared = prepare_denoising_batch(
                model.config, batch, model.mask_id, rng, training=True
            )
        torch.testing.assert_close(rng.get_state(), before)
        torch.testing.assert_close(prepared.input_ids, batch.input_ids)
        torch.testing.assert_close(prepared.target_ids, batch.target_ids)
        torch.testing.assert_close(prepared.prediction_slots, torch.arange(4))
        torch.testing.assert_close(prepared.loss_weights, torch.ones(4))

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
            prepared = prepare_denoising_batch(
                model.config, batch, model.mask_id, torch.Generator(), training=True
            )
        self.assertEqual(draw.call_args.args[0], 3)
        torch.testing.assert_close(prepared.target_ids, batch.target_ids)
        torch.testing.assert_close(prepared.loss_weights, torch.ones(9))

    @requires_cuda
    def test_mixed_loss_and_gradients(self) -> None:
        """Compare a mixed batch with individual block and next-token predictions."""
        model = DiffusionModel(config(), vocab_size=264).cuda()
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
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            actual = denoising_loss(model, batch, torch.Generator().manual_seed(0))

        # The first block reveals only 261. Its three masked targets have
        # weight two. The following EOS has weight one. The final sample
        # has no masks, even though it too consists of just an EOS target.
        sample, ar_sample = sample.cuda(), ar_sample.cuda()
        first = model(torch.tensor([[1, 264, 261, 264, 264]], device="cuda"))[
            0, [1, 3, 4]
        ]
        tail = model(
            torch.tensor([[1, 260, 261, 262, 263, 264, 264, 264, 264]], device="cuda")
        )[0, 5:6]
        expected = 2 * F.cross_entropy(first, sample[[1, 3, 4]], reduction="sum")
        expected += F.cross_entropy(tail, sample[-1:])
        for position in range(1, len(ar_sample)):
            logits = model(ar_sample[None, :position])[:, -1]
            expected += F.cross_entropy(logits, ar_sample[position : position + 1])
        count = batch.target_ids.numel()
        torch.testing.assert_close(
            actual / count, expected / count, atol=0.02, rtol=0.05
        )
        parameters = tuple(model.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(actual / count, parameters),
            torch.autograd.grad(expected / count, parameters),
            atol=0.02,
            rtol=0.05,
        )

    def test_generation_width(self) -> None:
        """Only training samples widths. Generation keeps BOS outside its output."""
        model = DiffusionModel(config(), vocab_size=264).eval()
        batch = collate_packed_batch([torch.tensor([1, 260, 261, 2])])
        with patch("silt.data.diffusion.masking.sample_block_sizes") as draw:
            prepared = prepare_denoising_batch(
                model.config, batch, model.mask_id, torch.Generator(), training=False
            )
            draw.assert_not_called()
        self.assertEqual(prepared.packing.max_seqlen, model.config.tokens_per_block)
        sizes = []
        model.transformer.register_forward_pre_hook(
            lambda module, args: sizes.append(args[0].shape[1])
        )
        ids = denoise(model, 2, 1.0)
        self.assertEqual(sizes[0], 5)
        self.assertEqual(ids.shape[1], sizes[-1] - 1)
        self.assertFalse((ids == 1).any())
