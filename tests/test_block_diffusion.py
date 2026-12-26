"""Check block boundaries, mask accounting, and prefix-conditioned generation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from pydantic import ValidationError

from silt.checkpoint import CheckpointManager
from silt.config import BlockDiffusionConfig, TrainingConfig
from silt.data import collate_packed_batch
from silt.data.blocks import pack_blocks
from silt.diffusion import denoising_loss
from silt.inference.diffusion import denoise
from silt.models import DiffusionModel, build_model
from silt.tokenizers import SpecialToken, UnicodeBPE


def make_denoiser(width: int = 4) -> DiffusionModel:
    """Build a tiny model with two layers to catch indirect leakage."""
    config = BlockDiffusionConfig(
        n_layer=2,
        n_head=2,
        n_embd=16,
        dropout=0,
        context_length=12,
        tokens_per_block=width,
    )
    return DiffusionModel(config, vocab_size=264).eval()


class BlockDiffusionTest(unittest.TestCase):
    """Compare packed training with independent growing canvases."""

    def test_explicit_block_times(self) -> None:
        """Each block has its own t, including tails and blocks with no masks."""
        model = make_denoiser()
        batch = collate_packed_batch([torch.tensor([1, 260, 261, 262, 263, 260, 2])])
        inputs = []

        def capture_input(module, args):
            inputs.append(args[0].clone())

        model.transformer.register_forward_pre_hook(capture_input)
        times = torch.tensor([0.5, 1.0])
        with patch("silt.diffusion.sample_timesteps", return_value=times):
            value = denoising_loss(model, batch, torch.Generator().manual_seed(0))
        expected = torch.tensor(
            [264, 261, 264, 264, 264, 264, 264, 264, 260, 261, 262, 263]
        )
        masked = expected == model.mask_id
        torch.testing.assert_close(
            inputs[0][masked], model.mask_embedding.expand_as(inputs[0][masked])
        )
        torch.testing.assert_close(
            inputs[0][~masked], model.token_embedding(expected[~masked])
        )
        first = model(expected[None, :4])[0, [0, 2, 3]]
        tail = model(torch.cat([expected[8:], expected[4:8]])[None])[0, 4:6]
        ce = torch.nn.functional.cross_entropy
        reference = 2 * ce(first, torch.tensor([260, 262, 263]), reduction="sum")
        reference += ce(tail, torch.tensor([260, 2]), reduction="sum")
        torch.testing.assert_close(value, reference)

    def test_no_masks(self) -> None:
        """An entirely clean minibatch has a differentiable zero loss."""
        model = make_denoiser()
        batch = collate_packed_batch([torch.tensor([1, 260, 2])])
        with patch(
            "silt.diffusion.sample_timesteps", return_value=torch.tensor([1e-6])
        ):
            loss = denoising_loss(model, batch, torch.Generator().manual_seed(0))
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertEqual(model.mask_embedding.grad.norm().item(), 0)

    def test_packed_parity(self) -> None:
        """Match logits and gradients including clean prefix projections."""
        model = make_denoiser().double()
        samples = [
            torch.tensor([1, 260, 261, 2]),
            torch.tensor([1, 261, 261, 260, 262, 263, 260, 260, 260, 2]),
            torch.tensor([1, 261, 262, 261, 263, 2]),
        ]
        batch = collate_packed_batch(samples)
        blocks = pack_blocks(batch.target_ids, batch.packing, 4, 264)
        self.assertEqual(
            blocks.clean_blocks.tolist(),
            [
                [260, 261, 2, 264],
                [261, 261, 260, 262],
                [263, 260, 260, 260],
                [2, 264, 264, 264],
                [261, 262, 261, 263],
                [2, 264, 264, 264],
            ],
        )
        noisy = blocks.clean_blocks.clone()
        noisy[:, ::2] = 264
        ids = torch.cat([noisy, blocks.clean_blocks[blocks.has_successor]]).flatten()
        packed = model(ids, packing=blocks.packing)[: noisy.numel()]
        reference = []
        index = 0
        for sample in samples:
            for start in range(0, len(sample) - 1, 4):
                canvas = torch.cat([sample[1 : 1 + start], noisy[index]])
                reference.append(model(canvas[None])[0, -4:])
                index += 1
        expected = torch.cat(reference)
        torch.testing.assert_close(packed, expected)
        weights = torch.randn_like(expected)
        torch.testing.assert_close(
            torch.autograd.grad(packed, tuple(model.parameters()), weights),
            torch.autograd.grad(expected, tuple(model.parameters()), weights),
        )

    def test_no_future_attention(self) -> None:
        """New blocks cannot change previous states even across layers."""
        model = make_denoiser()
        ids = torch.tensor([[260, 261, 262, 263, 264, 264, 261, 264]])
        torch.testing.assert_close(model(ids)[:, :4], model(ids[:, :4]))
        changed = ids.clone()
        changed[0, 0] = 261
        self.assertFalse(torch.allclose(model(changed)[:, 4:], model(ids)[:, 4:]))

    def test_tail(self) -> None:
        """An EOS-only tail and a full masked block look alike and pay only real loss."""
        model = make_denoiser()
        batch = collate_packed_batch(
            [torch.tensor([1, 260, 261, 262, 263, 2]), torch.tensor([1, 2])]
        )
        with torch.no_grad():
            model.lm_head.weight.zero_()

        def check_input(module, args):
            torch.testing.assert_close(
                args[0][4:12], model.mask_embedding.expand(8, -1)
            )

        model.transformer.register_forward_pre_hook(check_input)
        with patch("silt.diffusion.sample_timesteps", return_value=torch.ones(3)):
            loss = denoising_loss(model, batch, torch.Generator().manual_seed(43))
        torch.testing.assert_close(loss, 6 * torch.tensor(264.0).log())

    def test_end_positions(self) -> None:
        """Every offset can contain a single EOS, including a new block for exact multiples."""
        samples = [torch.tensor([1] + [260] * n + [2]) for n in range(1, 9)]
        batch = collate_packed_batch(samples)
        blocks = pack_blocks(batch.target_ids, batch.packing, 4, 264)
        ends = blocks.clean_blocks == SpecialToken.EOS
        self.assertEqual(ends.sum(dim=0).tolist(), [2, 2, 2, 2])
        self.assertEqual(
            blocks.has_successor.sum().item(), sum(n // 4 for n in range(1, 9))
        )
        self.assertFalse(ends[blocks.has_successor].any())

    def test_masked_block_hides_document_length(self) -> None:
        """Identical masks cannot distinguish a short tail from a continuing sample."""
        model = make_denoiser()
        batch = collate_packed_batch(
            [torch.tensor([1] + [260] * n + [2]) for n in range(1, 9)]
        )
        blocks = pack_blocks(batch.target_ids, batch.packing, 4, 264)
        # Include clean copies in the same forward to catch leakage through later layers.
        noisy = torch.full_like(blocks.clean_blocks, 264)
        packed = torch.cat([noisy, blocks.clean_blocks[blocks.has_successor]]).flatten()
        actual = model(packed, packing=blocks.packing)[: noisy.numel()].view(
            len(noisy), 4, -1
        )
        first = blocks.packing.position_ids[: noisy.numel() : 4] == 0
        expected = model(torch.full((1, 4), 264))
        torch.testing.assert_close(actual[first], expected.expand(8, -1, -1))

    def test_no_split_utf8(self) -> None:
        """Even one-token blocks must never leave a partial byte sequence."""
        tok = UnicodeBPE(list("abcd"), [])
        for width in (1, 2, 3, 4):
            model = make_denoiser(width)
            ids = denoise(model, 16, 1.0)
            self.assertFalse((ids == 264).any())
            for row in ids.tolist():
                self.assertNotIn("\ufffd", tok.decode(row))

    def test_generation(self) -> None:
        """Finish rows independently and preserve tokens when the canvas grows."""
        model = make_denoiser()
        calls = []

        def check_block(module, args):
            calls.append(args[0].clone())

        def force_tokens(module, args, output):
            logits = torch.full_like(output, -torch.inf)
            logits[:, 260] = 0
            if len(calls) <= 4 or len(calls) > 8:
                logits[0, 260] = -torch.inf
                logits[0, 2] = 0
            return logits

        model.transformer.register_forward_pre_hook(check_block)
        model.lm_head.register_forward_hook(force_tokens)
        ids = denoise(model, 3, 1.0)
        self.assertEqual(
            [tuple(x.shape[:2]) for x in calls[::4]], [(3, 4), (2, 8), (2, 12)]
        )
        for i, x in enumerate(calls):
            start = i // 4 * 4
            torch.testing.assert_close(
                x[:, :start], model.token_embedding.weight[260].expand_as(x[:, :start])
            )
            self.assertTrue(
                (
                    (x[:, start:] == model.mask_embedding).all(-1).sum(1) == 4 - i % 4
                ).all()
            )
        self.assertEqual(
            ids.tolist(), [[2] + [0] * 11, [260] * 8 + [2, 0, 0, 0], [260] * 12]
        )

    def test_preset_and_reload(self) -> None:
        """Check a real preset, context constraints and strict snapshot reload."""
        p = Path(__file__).resolve().parents[1] / "configs/block_diffusion.json"
        config = TrainingConfig.model_validate_json(p.read_text())
        self.assertIsInstance(config.model, BlockDiffusionConfig)
        self.assertEqual(config.model.noise_type, "masked")
        with self.assertRaises(ValidationError):
            make_denoiser(width=5)
        tokenizer = UnicodeBPE(list("abcd"), [])
        config.model = make_denoiser().config
        model = build_model(config.model, vocab_size=tokenizer.vocab_size)
        with TemporaryDirectory() as tmp:
            manager = CheckpointManager.create(Path(tmp) / "run", config, tokenizer, {})
            manager.save_model(model, name="best", step=1)
            loaded = manager.load_model().eval()
            self.assertEqual(loaded.config, config.model)
            ids = torch.tensor([[260, 264, 261, 264]])
            torch.testing.assert_close(model(ids), loaded(ids))
