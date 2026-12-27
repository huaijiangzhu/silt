"""Mixed block diffusion, generation and checkpoint integration."""

import argparse
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lance
import pyarrow as pa
import torch

from silt.checkpoint import load_checkpoint, save_checkpoint
from silt.config import MixedBlockDiffusionConfig
from silt.data import collate_packed_batch
from silt.diffusion import denoising_loss
from silt.generate import sample
from silt.inference.diffusion import denoise
from silt.models import DiffusionModel
from silt.tokenizers import UnicodeBPE
from silt.train import train
from tests import requires_cuda


def make_model(width: int = 4) -> DiffusionModel:
    """Build a tiny denoiser with two attention layers and all byte IDs."""
    config = MixedBlockDiffusionConfig(
        n_layer=2,
        n_head=2,
        n_embd=16,
        context_length=12,
        dropout=0,
        tokens_per_block=width,
        training_block_sizes=(1, width),
    )
    return DiffusionModel(config, vocab_size=264).eval()


class DiffusionTest(unittest.TestCase):
    """Check block-causal generation, training and checkpoint round trips."""

    @requires_cuda
    def test_no_masks(self) -> None:
        """An entirely clean minibatch has a differentiable zero loss."""
        model = make_model().cuda()
        batch = collate_packed_batch([torch.tensor([1, 260, 2])])
        with (
            patch(
                "silt.data.diffusion.masking.sample_timesteps",
                return_value=torch.tensor([1e-6]),
            ),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            loss = denoising_loss(model, batch, torch.Generator().manual_seed(0))
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertEqual(model.mask_embedding.grad.norm().item(), 0)

    def test_no_future_attention(self) -> None:
        """New blocks cannot change previous states even across layers."""
        model = make_model()
        ids = torch.tensor([[1, 260, 261, 262, 263, 264, 264, 261, 264]])
        torch.testing.assert_close(model(ids)[:, :5], model(ids[:, :5]))
        changed = ids.clone()
        changed[0, 1] = 261
        self.assertFalse(torch.allclose(model(changed)[:, 5:], model(ids)[:, 5:]))

    def test_no_split_utf8(self) -> None:
        """Each block must end on a complete UTF-8 character."""
        tok = UnicodeBPE(list("abcd"), [])
        for width in (2, 3, 4):
            model = make_model(width)
            ids = denoise(model, 16, 1.0)
            self.assertFalse((ids == 264).any())
            for row in ids.tolist():
                self.assertNotIn("\ufffd", tok.decode(row))

    def test_generation(self) -> None:
        """Finish rows independently and preserve tokens when the canvas grows."""
        model = make_model()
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
            [tuple(x.shape[:2]) for x in calls[::4]], [(3, 5), (2, 9), (2, 13)]
        )
        for i, x in enumerate(calls):
            start = i // 4 * 4
            torch.testing.assert_close(
                x[:, 1 : start + 1],
                model.token_embedding.weight[260].expand_as(x[:, 1 : start + 1]),
            )
            self.assertTrue(
                (
                    (x[:, start + 1 :] == model.mask_embedding).all(-1).sum(1)
                    == 4 - i % 4
                ).all()
            )
        self.assertEqual(
            ids.tolist(), [[2] + [0] * 11, [260] * 8 + [2, 0, 0, 0], [260] * 12]
        )

    def test_checkpoint_and_weight_tying(self) -> None:
        """Reload the input-only mask and keep shared weights across conversions."""
        ids = torch.tensor([[264, 260, 264]])
        for tied in (True, False):
            config = make_model().config.model_copy(
                update={"tie_word_embeddings": tied}
            )
            model = DiffusionModel(config, vocab_size=264)
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.safetensors"
                save_checkpoint(path, model, 1)
                clone = DiffusionModel(config, vocab_size=264)
                load_checkpoint(path, clone)
            self.assertEqual(clone(ids).shape[-1], 264)
            torch.testing.assert_close(clone(ids), model(ids))
            clone.to("meta")
            self.assertIs(clone.lm_head.weight is clone.token_embedding.weight, tied)

    @requires_cuda
    def test_training_and_reload(self) -> None:
        """Fit and generate from both snapshots without reporting AR perplexity."""
        presets = Path(__file__).resolve().parents[1] / "configs"
        preset = json.loads((presets / "tiny.json").read_text())
        preset["model"].update(
            type="mixed_block_diffusion",
            tokens_per_block=4,
            training_block_sizes=[1, 4, 8],
        )
        preset["max_training_tokens"] = 256
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, run = root / "data.lance", root / "run"
            texts = [f"今天 {i}！😂" for i in range(32)]
            lance.write_dataset(
                pa.table({"source": ["a"] * 32, "text": texts}), str(path)
            )
            settings = root / "config.json"
            settings.write_text(json.dumps(preset))
            with redirect_stdout(io.StringIO()):
                train(
                    argparse.Namespace(
                        config=settings,
                        data=str(path),
                        version=None,
                        source=["a"],
                        out=run,
                        device="cuda",
                    )
                )
            last = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
            self.assertEqual(last["objective"], "mixed_block_diffusion")
            self.assertNotIn("val_perplexity", last)
            for name in ("best", "last"):
                self.assertEqual(len(sample(run, 8, checkpoint=name)), 8)
