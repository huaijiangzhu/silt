"""Check uniform training widths against causal and independent reference passes."""

import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.nn.attention.flex_attention import create_mask

from benchmarks.attention import batched_causal_logits
from silt.config import MaskedBlockDenoisingConfig, ModelConfig, TrainingConfig
from silt.data import SampleReader, tokenize_documents
from silt.models import LanguageModel
from silt.objectives import MaskedBlockDenoising
from silt.objectives.attention_masks import build_block_denoising_attention_mask
from silt.objectives.block_attention import (
    MASK_ID,
    pack_mixed_blocks,
    sample_block_sizes,
)
from silt.tokenizers import SpecialToken, UnicodeBPE
from tests import make_test_batch, requires_cuda


def config() -> ModelConfig:
    """Use two layers to detect indirect leaks through shared clean states."""
    return ModelConfig(
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0,
        context_length=16,
    )


def reference_block_logits(
    objective: MaskedBlockDenoising, input_ids: torch.Tensor, width: int
) -> torch.Tensor:
    """Run one clean prefix and one noisy block with an explicit SDPA mask."""
    model = objective.model
    # The final row is the mask, indexed by -1 in this reference implementation.
    table = torch.cat((model.token_embedding.weight, objective.mask_embedding[None]))
    hidden = table[input_ids].unsqueeze(0)
    positions = torch.arange(len(input_ids), device=input_ids.device)
    blocks = positions // width
    visible = blocks[:, None] >= blocks[None, :]
    rotations = model.transformer.rotary_position_embedding(positions)
    for layer in model.transformer.blocks:
        hidden = layer(hidden, rotations, visible)
    return model.lm_head(model.transformer.final_norm(hidden))[0]


class MixedBlocksTest(unittest.TestCase):
    """Test both prediction tasks in one packed forward."""

    def test_sampling(self) -> None:
        """Sample the three preset widths with equal probability."""
        path = (
            Path(__file__).resolve().parents[1] / "configs/mixed_block_diffusion.json"
        )
        preset = TrainingConfig.model_validate_json(path.read_text())
        self.assertEqual(preset.objective.block_sizes, (1, 4, 8))
        draws = sample_block_sizes(30000, (1, 4, 8), torch.Generator().manual_seed(1))
        for width in (1, 4, 8):
            self.assertLess(abs(int((draws == width).sum()) - 10000), 400)

    def test_visible_keys(self) -> None:
        """Mix two AR queries with [A, A′, B′] from a different sample."""
        batch = make_test_batch(
            [torch.tensor([1, 5, 2]), torch.tensor([1, 4, 5, 6, 7, 2])]
        )
        blocks = pack_mixed_blocks(batch, torch.tensor([1, 4]))
        self.assertEqual(
            blocks.positions_in_sample.tolist(),
            [0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7],
        )
        with patch(
            "silt.objectives.attention_masks.compiled_create_block_mask", create_mask
        ):
            allowed = build_block_denoising_attention_mask(blocks.visible_ranges)[0, 0]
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

    def test_position_in_sample_and_packed_visibility(self) -> None:
        """B and B′ share positions but B′ must never see the answers in B."""
        batch = make_test_batch(
            [torch.tensor([1, 9, 2]), torch.arange(11), torch.tensor([1, 2])]
        )
        blocks = pack_mixed_blocks(batch, torch.tensor([1, 4, 4]))
        # An AR sample, two clean blocks and three noisy copies, then a short tail.
        self.assertEqual(
            blocks.positions_in_sample.tolist(),
            [0, 1] + list(range(8)) + list(range(12)) + list(range(4)),
        )
        with patch(
            "silt.objectives.attention_masks.compiled_create_block_mask", create_mask
        ):
            visible = build_block_denoising_attention_mask(blocks.visible_ranges)[0, 0]
        # B′ can see clean A and itself, C′ can see both clean blocks and itself.
        self.assertEqual(
            visible[14].nonzero().flatten().tolist(), [2, 3, 4, 5, 14, 15, 16, 17]
        )
        self.assertEqual(
            visible[18].nonzero().flatten().tolist(),
            list(range(2, 10)) + list(range(18, 22)),
        )

    def test_context_boundary_and_carry(self) -> None:
        """Count BOS in the first block and reuse a carry without scoring it twice."""
        settings = config()
        tokenizer = UnicodeBPE(list("abc"), [])
        text = "abc" * 10
        reader = SampleReader(
            tokenize_documents([text], tokenizer),
            max_targets_per_sample=settings.context_length - 1,
        )
        samples = reader.read_samples(31, split_to_fit=True)
        self.assertEqual([len(sample) for sample in samples], [16, 16, 2])
        batch = make_test_batch(samples)
        self.assertEqual(batch.target_ids.tolist(), tokenizer.encode(text)[1:])
        self.assertEqual(batch.target_ids.tolist().count(SpecialToken.EOS), 1)
        for width in (4, 8):
            blocks = pack_mixed_blocks(batch, torch.full((3,), width))
            self.assertEqual(blocks.positions_in_sample.max().item(), 15)
            self.assertEqual(
                blocks.targets_per_denoising_block.tolist(),
                ([width - 1] + [width] * (16 // width - 1)) * 2 + [1],
            )
            first_targets = blocks.target_to_input_index[batch.sample_offsets[:-1]]
            torch.testing.assert_close(
                blocks.input_ids[first_targets - 1],
                torch.stack([s[0] for s in samples]),
            )
            self.assertTrue(
                (blocks.input_ids[blocks.target_to_input_index] == MASK_ID).all()
            )

    @requires_cuda
    def test_mixed_logits_and_gradients(self) -> None:
        """Match AR next-token logits and each diffusion block with its real prefix."""
        objective = MaskedBlockDenoising(
            LanguageModel(config(), vocab_size=264),
            MaskedBlockDenoisingConfig(block_sizes=(1, 4, 8), noise_seed=0),
        ).cuda()
        model = objective.model
        samples = [
            torch.tensor([1, 260, 261, 2]),
            torch.tensor([1, 262, 261, 260, 263, 2]),
            torch.tensor([260] + [261, 263, 260] * 4 + [261, 263, 2]),
            torch.tensor([1, 2]),
        ]
        widths = torch.tensor([1, 4, 8, 8])
        batch = make_test_batch(samples)
        blocks = pack_mixed_blocks(batch, widths)
        self.assertEqual(blocks.targets_per_denoising_block.tolist(), [3, 2, 7, 8, 1])
        scores = torch.arange(len(batch.target_ids)) % 2 == 0
        scores |= blocks.autoregressive
        blocks.input_ids[blocks.target_to_input_index[~scores]] = batch.target_ids[
            ~scores
        ]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden_states = objective.encode_blocks(blocks)
            logits = model.lm_head(
                hidden_states[blocks.target_to_input_index.cuda()]
            ).float()
        torch.testing.assert_close(
            logits[:3],
            batched_causal_logits(model, samples[0][None, :-1].cuda())[0],
            atol=0.02,
            rtol=0.05,
        )

        reference = []
        start = len(samples[0]) - 1
        for sample, width in zip(samples[1:], widths.tolist()[1:]):
            for offset in range(0, len(sample), width):
                first = max(1, offset)
                end = min(offset + width, len(sample))
                n = end - first
                canvas = torch.full((offset + width,), MASK_ID)
                canvas[:first] = sample[:first]
                canvas[first:end] = blocks.input_ids[
                    blocks.target_to_input_index[start : start + n]
                ]
                reference.append(
                    reference_block_logits(objective, canvas.cuda(), width)[first:end]
                )
                start += n
        expected = torch.cat(reference)
        torch.testing.assert_close(logits[3:], expected, atol=0.02, rtol=0.05)
        weights = torch.randn_like(expected) / expected.numel() ** 0.5
        params = tuple(objective.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(logits[3:], params, weights),
            torch.autograd.grad(expected, params, weights),
            atol=0.02,
            rtol=0.05,
        )

    def test_ar_scores_every_target(self) -> None:
        """Use shifted clean inputs even for a continuation and an EOS-only tail."""
        samples = [torch.tensor([260, 261, 262, 2]), torch.tensor([1, 2])]
        batch = make_test_batch(samples)
        blocks = pack_mixed_blocks(batch, torch.tensor([1, 1]))
        torch.testing.assert_close(blocks.input_ids, batch.input_ids)
        torch.testing.assert_close(blocks.target_to_input_index, torch.arange(4))
        self.assertTrue(blocks.autoregressive.all())
        self.assertEqual(blocks.targets_per_denoising_block.numel(), 0)

    def test_mixed_objective(self) -> None:
        """EOS is a real target, a padded suffix contributes no loss, and AR stays clean."""
        samples = [
            torch.tensor([1, 260, 2]),
            torch.tensor([1, 261, 262, 263, 260, 2]),
            torch.tensor([1, 261, 2]),
        ]
        model = LanguageModel(config(), vocab_size=264)
        objective = MaskedBlockDenoising(
            model, MaskedBlockDenoisingConfig(block_sizes=(1, 4, 8), noise_seed=0)
        )
        with (
            patch(
                "silt.objectives.masked_block_denoising.sample_block_sizes",
                return_value=torch.tensor([1, 4, 8]),
            ),
            patch(
                "silt.objectives.masking.sample_timesteps", return_value=torch.ones(3)
            ) as draw,
            patch.object(
                objective,
                "encode_blocks",
                side_effect=lambda blocks: torch.zeros(
                    len(blocks.input_ids), model.config.n_embd
                ),
            ),
        ):
            loss = objective(make_test_batch(samples), batch_index=0)
        self.assertEqual(draw.call_args.args[0], 3)
        # With uniform logits, the total is log(V) times two AR targets
        # and the normalized contributions of blocks of lengths 3, 2 and 2.
        expected = (2 + 4 + 3 + 3) * torch.tensor(
            float(model.lm_head.out_features)
        ).log()
        torch.testing.assert_close(loss, expected)

    @requires_cuda
    def test_mixed_loss_and_gradients(self) -> None:
        """Compare a mixed batch with individual block and next-token predictions."""
        objective = MaskedBlockDenoising(
            LanguageModel(config(), vocab_size=264),
            MaskedBlockDenoisingConfig(block_sizes=(1, 4, 8), noise_seed=0),
        ).cuda()
        model = objective.model
        sample = torch.tensor([1, 260, 261, 262, 263, 2])
        ar_sample = torch.tensor([1, 260, 2])
        samples = [sample, ar_sample, torch.tensor([1, 2])]
        with (
            patch(
                "silt.objectives.masked_block_denoising.sample_block_sizes",
                return_value=torch.tensor([4, 1, 4]),
            ),
            patch(
                "silt.objectives.masking.sample_timesteps",
                return_value=torch.tensor([0.5, 1.0, 1e-6]),
            ),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            actual = objective(make_test_batch(samples), batch_index=0)

        # The first block reveals only 261. Its two masked targets have
        # weight 4/2. The next block predicts 263 and EOS at weight 3/2.
        # The final sample has no masks.
        sample, ar_sample = sample.cuda(), ar_sample.cuda()
        first = reference_block_logits(
            objective, torch.tensor([1, MASK_ID, 261, MASK_ID], device="cuda"), 4
        )[[1, 3]]
        tail = reference_block_logits(
            objective,
            torch.tensor([1, 260, 261, 262] + [MASK_ID] * 4, device="cuda"),
            4,
        )[4:6]
        expected = 4 * F.cross_entropy(first, sample[[1, 3]], reduction="mean")
        expected += 3 * F.cross_entropy(tail, sample[-2:], reduction="mean")
        logits = batched_causal_logits(model, ar_sample[None, :-1])[0]
        expected += F.cross_entropy(logits, ar_sample[1:], reduction="sum")
        count = sum(len(s) - 1 for s in samples)
        torch.testing.assert_close(
            actual / count, expected / count, atol=0.02, rtol=0.05
        )
        parameters = tuple(objective.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(actual / count, parameters),
            torch.autograd.grad(expected / count, parameters),
            atol=0.02,
            rtol=0.05,
        )
