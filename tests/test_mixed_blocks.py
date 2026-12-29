"""Check uniform training widths against causal and independent reference passes."""

import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from pydantic import ValidationError
from torch.nn import functional as F

from silt.config import AutoregressiveConfig, MixedBlockDiffusionConfig, TrainingConfig
from silt.data import DocumentDataset, collate_packed_batch, pack_sequences
from silt.data.diffusion import prepare_denoising_batch
from silt.data.diffusion.blocks import pack_mixed_blocks, sample_block_sizes
from silt.diffusion import denoising_loss
from silt.inference.diffusion import denoise
from silt.models import AutoregressiveModel, DiffusionModel
from silt.tokenizers import SpecialToken, UnicodeBPE
from tests import requires_cuda


def config(width: int = 4) -> MixedBlockDiffusionConfig:
    """Use two layers to detect indirect leaks through shared clean states."""
    return MixedBlockDiffusionConfig(
        n_layer=2,
        n_head=2,
        n_embd=32,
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
        """Mix two AR queries with [A, A′, B′] from a different sample."""
        batch = collate_packed_batch(
            [torch.tensor([1, 5, 2]), torch.tensor([1, 4, 5, 6, 7, 2])]
        )
        blocks = pack_mixed_blocks(batch, torch.tensor([1, 4]), 264)
        packing = blocks.packing
        self.assertEqual(
            packing.position_ids.tolist(), [0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7]
        )
        indices = torch.arange(14)
        allowed = packing.allows_attention(indices[:, None], indices[None, :])
        # Clean A and noisy A′ each have their own BOS.
        # B′ sees clean A but never A′. A′ cannot see its own answer.
        visible = (
            [[0], [0, 1]]
            + [[2, 3, 4, 5]] * 4
            + [[6, 7, 8, 9]] * 4
            + [[2, 3, 4, 5, 10, 11, 12, 13]] * 4
        )
        for row, expected in zip(allowed, visible, strict=True):
            self.assertEqual(row.nonzero().flatten().tolist(), expected)

    def test_context_boundary_and_carry(self) -> None:
        """Count BOS in the first block and reuse a carry without scoring it twice."""
        settings = config()
        tokenizer = UnicodeBPE(list("abc"), [])
        text = "abc" * 10
        groups = pack_sequences(
            DocumentDataset([text], tokenizer),
            context_length=settings.context_length,
            max_targets_per_sample=settings.max_targets_per_sample,
            split_to_fit=False,
        )
        samples = [sample for group in groups for sample in group]
        self.assertEqual([len(sample) for sample in samples], [16, 16, 2])
        batch = collate_packed_batch(samples)
        self.assertEqual(batch.target_ids.tolist(), tokenizer.encode(text)[1:])
        self.assertEqual(batch.target_ids.tolist().count(SpecialToken.EOS), 1)
        for width in (4, 8):
            blocks = pack_mixed_blocks(batch, torch.full((3,), width), 264)
            self.assertEqual(blocks.packing.position_ids.max().item(), 15)
            self.assertEqual(
                blocks.diffusion_lengths.tolist(),
                ([width - 1] + [width] * (16 // width - 1)) * 2 + [1],
            )
            first_targets = blocks.target_slots[batch.packing.sample_offsets[:-1]]
            torch.testing.assert_close(
                blocks.input_ids[first_targets - 1],
                torch.stack([s[0] for s in samples]),
            )
            self.assertTrue((blocks.input_ids[blocks.target_slots] == 264).all())

    @requires_cuda
    def test_mixed_logits_and_gradients(self) -> None:
        """Match AR next-token logits and each diffusion block with its real prefix."""
        model = DiffusionModel(config(), vocab_size=264).cuda()
        samples = [
            torch.tensor([1, 260, 261, 2]),
            torch.tensor([1, 262, 261, 260, 263, 2]),
            torch.tensor([260] + [261, 263, 260] * 4 + [261, 263, 2]),
            torch.tensor([1, 2]),
        ]
        widths = torch.tensor([1, 4, 8, 8])
        batch = collate_packed_batch(samples)
        blocks = pack_mixed_blocks(batch, widths, model.mask_id)
        self.assertEqual(blocks.diffusion_lengths.tolist(), [3, 2, 7, 8, 1])
        scores = torch.arange(len(batch.target_ids)) % 2 == 0
        scores |= blocks.autoregressive
        blocks.input_ids[blocks.target_slots[~scores]] = batch.target_ids[~scores]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(blocks.input_ids.cuda(), packing=blocks.packing.to("cuda"))[
                blocks.target_slots
            ].float()

        ar = AutoregressiveModel(
            AutoregressiveConfig(
                n_layer=2, n_head=2, n_embd=32, dropout=0, context_length=16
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
            for offset in range(0, len(sample), width):
                first = max(1, offset)
                end = min(offset + width, len(sample))
                n = end - first
                canvas = torch.full((offset + width,), model.mask_id)
                canvas[:first] = sample[:first]
                canvas[first:end] = blocks.input_ids[
                    blocks.target_slots[start : start + n]
                ]
                reference.append(reference_model(canvas[None].cuda())[0, first:end])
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
                batch, model.mask_id, rng, block_sizes=model.config.training_block_sizes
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
                batch,
                model.mask_id,
                torch.Generator(),
                block_sizes=model.config.training_block_sizes,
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
            prepared = prepare_denoising_batch(
                batch,
                model.mask_id,
                torch.Generator().manual_seed(0),
                block_sizes=model.config.training_block_sizes,
            )
            actual = denoising_loss(model, prepared.to("cuda", non_blocking=True))

        # The first block reveals only 261. Its two masked targets have
        # weight two. The next block predicts 263 and EOS at weight one.
        # The final sample has no masks.
        sample, ar_sample = sample.cuda(), ar_sample.cuda()
        first = model(torch.tensor([[1, 264, 261, 264]], device="cuda"))[0, [1, 3]]
        tail = model(
            torch.tensor([[1, 260, 261, 262, 264, 264, 264, 264]], device="cuda")
        )[0, 4:6]
        expected = 2 * F.cross_entropy(first, sample[[1, 3]], reduction="sum")
        expected += F.cross_entropy(tail, sample[-2:], reduction="sum")
        with patch.object(model.transformer, "tokens_per_block", 1):
            logits = model(ar_sample[None, :-1])[0]
            expected += F.cross_entropy(logits, ar_sample[1:], reduction="sum")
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
                batch,
                model.mask_id,
                torch.Generator(),
                block_sizes=model.config.tokens_per_block,
            )
            draw.assert_not_called()
        self.assertEqual(len(prepared.input_ids), model.config.tokens_per_block)
        sizes = []
        model.transformer.register_forward_pre_hook(
            lambda module, args: sizes.append(args[0].shape[1])
        )
        ids = denoise(model, 2, 1.0)
        self.assertEqual(sizes[0], 4)
        self.assertEqual(ids.shape[1], sizes[-1] - 1)
        self.assertFalse((ids == 1).any())
