"""Masked diffusion, hidden feedback and checkpoint integration."""

import argparse
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import lance
import pyarrow as pa
import torch

from silt.checkpoint import CheckpointManager, save_checkpoint
from silt.config import DiffusionConfig, LoopholingConfig, TrainingConfig
from silt.data import collate_packed_batch
from silt.diffusion import denoising_loss, sample_masks
from silt.generate import sample
from silt.inference.diffusion import denoise
from silt.models import DiffusionModel
from silt.tokenizers import UnicodeBPE, save_tokenizer
from silt.train import loss, train


def make_model(
    probability: float, *, feedback: Literal["none", "hidden_states"] = "hidden_states"
) -> DiffusionModel:
    """Build a tiny deterministic denoiser with all byte IDs available."""
    config = DiffusionConfig(
        n_layer=1,
        n_head=2,
        n_embd=16,
        context_length=8,
        dropout=0,
        loopholing=LoopholingConfig(
            feedback=feedback, self_conditioning_probability=probability
        ),
        sample_length=6,
    )
    return DiffusionModel(config, vocab_size=264)


class DiffusionTest(unittest.TestCase):
    """Exercise clean targets and both directions of the hidden-state path."""

    def test_masks(self) -> None:
        """Never miss a short sample, and preserve each sample's total weight."""
        batch = collate_packed_batch([torch.tensor([1, 2]), torch.arange(8)])
        rng = torch.Generator().manual_seed(71)
        for _ in range(20):
            mask, weights = sample_masks(batch.packing, rng)
            self.assertTrue(mask[0])
            self.assertAlmostEqual(weights[mask].sum().item(), 8, places=5)

    def test_attention(self) -> None:
        """Future tokens matter within a sample but cannot cross packed boundaries."""
        model = make_model(0.5)
        a, b = torch.tensor([1, 260, 261, 2]), torch.tensor([1, 263, 2])
        batch = collate_packed_batch([a, b])
        with self.assertRaisesRegex(TypeError, "causal"):
            loss(model, batch)
        packed = model(batch.target_ids, packing=batch.packing)
        separate = torch.cat([model(t[None, 1:])[0] for t in (a, b)])
        torch.testing.assert_close(packed, separate)
        changed = model(torch.tensor([[260, 263, 2]]))
        self.assertFalse(torch.allclose(packed[0], changed[0, 0]))

    def test_packed_attention_gradients(self) -> None:
        """Match bidirectional gradients against independent unpadded sequences."""
        model = make_model(0.5).double()
        mask_id = model.transformer.mask_id
        samples = [torch.tensor([1, mask_id, 261, 2]), torch.tensor([1, mask_id, 2])]
        batch = collate_packed_batch(samples)
        packed = model(batch.target_ids, packing=batch.packing)
        separate = torch.cat([model(row[None, 1:])[0] for row in samples])
        weights = torch.randn_like(packed)
        packed_grads = torch.autograd.grad(packed, model.parameters(), weights)
        separate_grads = torch.autograd.grad(separate, model.parameters(), weights)
        torch.testing.assert_close(packed_grads, separate_grads)

    def test_feedback(self) -> None:
        """The teacher sees identical noise, has no graph and runs only when enabled."""
        batch = collate_packed_batch([torch.tensor([1, 260, 261, 262, 2])])
        for feedback, probability, extra_pass in (
            ("none", 1.0, False),
            ("hidden_states", 0.0, False),
            ("hidden_states", 1.0, True),
        ):
            model = make_model(probability, feedback=feedback)
            calls = []

            def capture(module, args, kwargs, output, calls=calls):
                calls.append((args[0], kwargs.get("previous_hidden_states"), output))

            model.transformer.register_forward_hook(capture, with_kwargs=True)
            value = denoising_loss(model, batch, torch.Generator().manual_seed(42))
            self.assertEqual(len(calls), 2 if extra_pass else 1)
            noisy, previous_hidden_states, hidden_states = calls[-1]
            masked = noisy == 264
            self.assertTrue(masked.any())
            torch.testing.assert_close(noisy[~masked], batch.target_ids[~masked])
            if extra_pass:
                torch.testing.assert_close(noisy, calls[0][0])
                self.assertIs(previous_hidden_states, calls[0][2])
                self.assertFalse(previous_hidden_states.requires_grad)
            else:
                self.assertIsNone(previous_hidden_states)
            expected = torch.nn.functional.cross_entropy(
                model.lm_head(hidden_states[masked]), batch.target_ids[masked]
            )
            torch.testing.assert_close(value, expected * len(noisy))
            value.backward()
            grad = model.transformer.mask_embedding.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm(), 0)

    def test_sampling(self) -> None:
        """Start masked and carry the actual preceding hidden state between steps."""
        for feedback, probability in (
            ("none", 1.0),
            ("hidden_states", 0.0),
            ("hidden_states", 0.5),
        ):
            model = make_model(probability, feedback=feedback).eval()
            calls = []

            def capture(module, args, kwargs, output, calls=calls):
                calls.append(
                    (args[0].clone(), kwargs["previous_hidden_states"], output)
                )

            model.transformer.register_forward_hook(capture, with_kwargs=True)
            result = denoise(model, 8, 1.0)
            self.assertEqual(len(calls), 6)
            for i, (ids, previous_hidden_states, _) in enumerate(calls):
                self.assertTrue(((ids == 264).sum(1) == 6 - i).all())
                self.assertIs(
                    previous_hidden_states,
                    calls[i - 1][2] if feedback == "hidden_states" and i else None,
                )
                torch.testing.assert_close(ids[ids != 264], result[ids != 264])
            self.assertTrue((result < 264).all())

    def test_byte_sampling(self) -> None:
        """Out-of-order reveals must leave only complete UTF-8 byte sequences."""
        model = make_model(0.5).eval()
        tok = UnicodeBPE(list("abcd"), [])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(23)
            rows = denoise(model, 64, 1.0)
        for row in rows.tolist():
            # Check the entire canvas even when an earlier EOS stops decoding.
            tok.decode([i for i in row if i != 2])

    def test_legacy_diffusion_checkpoint(self) -> None:
        """Recover the denoiser and input-only mask from older config formats."""
        model = make_model(0.5)
        shared = model.config.model_dump(
            exclude={"type", "loopholing", "sample_length"}
        )
        legacy = {"sample_length": 6, "self_conditioning_probability": 0.5}
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "checkpoints").mkdir()
            save_tokenizer(UnicodeBPE(list("abcd"), []), run / "tokenizer.json")
            save_checkpoint(run / "checkpoints/best.safetensors", model, 1)
            for settings in (
                {"diffusion": legacy},
                {"type": "masked_diffusion", **legacy},
                {"type": "diffusion", **legacy},
            ):
                (run / "config.json").write_text(
                    json.dumps({"model": shared | settings})
                )
                loaded = CheckpointManager(run).load_model()
                self.assertEqual(loaded.config, model.config)
            plain = dict(
                shared,
                type="diffusion",
                sample_length=6,
                self_conditioning_probability=0,
            )
            (run / "config.json").write_text(json.dumps({"model": plain}))
            self.assertEqual(
                CheckpointManager(run).model_config.loopholing,
                LoopholingConfig(feedback="none", self_conditioning_probability=0),
            )
        self.assertIsInstance(loaded, DiffusionModel)
        self.assertEqual(loaded.config, model.config)
        mask_id = model.transformer.mask_id
        ids = torch.tensor([[mask_id, 260, mask_id]])
        self.assertEqual(loaded(ids).shape[-1], mask_id)
        torch.testing.assert_close(loaded(ids), model(ids))

    def test_training_and_reload(self) -> None:
        """Fit and generate from both snapshots without reporting AR perplexity."""
        presets = Path(__file__).resolve().parents[1] / "configs"
        preset = json.loads((presets / "tiny.json").read_text())
        config = TrainingConfig.model_validate_json(
            (presets / "loopholing.json").read_text()
        )
        preset["model"].update(
            config.model.model_dump(include={"type", "loopholing", "sample_length"})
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
                        device="cpu",
                    )
                )
            last = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
            self.assertEqual(last["objective"], "masked_denoising")
            self.assertNotIn("val_perplexity", last)
            for name in ("best", "last"):
                self.assertEqual(len(sample(run, 8, checkpoint=name)), 8)
