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

from silt.checkpoint import load_checkpoint, save_checkpoint
from silt.config import DiffusionConfig, LoopholingConfig, TrainingConfig
from silt.data import collate_packed_batch
from silt.diffusion import denoising_loss, sample_masks
from silt.generate import sample
from silt.inference.diffusion import denoise
from silt.models import DiffusionModel
from silt.tokenizers import UnicodeBPE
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
        """Compare against independent Bernoulli draws at each sampled time."""
        batch = collate_packed_batch([torch.tensor([1, 2]), torch.arange(8)])
        rng = torch.Generator().manual_seed(71)
        expected = torch.Generator().manual_seed(71)
        for _ in range(20):
            mask, weights = sample_masks(batch.packing, rng)
            t = 1 - torch.rand(2, generator=expected)
            times = torch.cat([t[:1], t[1:].expand(7)])
            torch.testing.assert_close(mask, torch.rand(8, generator=expected) < times)
            torch.testing.assert_close(weights, 1 / times)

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
        mask_id = model.mask_id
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

            def capture(module, args, output, calls=calls):
                calls.append((args[0], output))

            model.transformer.register_forward_hook(capture)
            seed = 7
            value = denoising_loss(model, batch, torch.Generator().manual_seed(seed))
            self.assertEqual(len(calls), 2 if extra_pass else 1)
            masked, weights = sample_masks(
                batch.packing, torch.Generator().manual_seed(seed)
            )
            self.assertTrue(masked.any())
            inputs = calls[0][0]
            torch.testing.assert_close(
                inputs[masked], model.mask_embedding.expand_as(inputs[masked])
            )
            torch.testing.assert_close(
                inputs[~masked], model.token_embedding(batch.target_ids[~masked])
            )
            if extra_pass:
                previous_hidden_states = calls[0][1]
                self.assertFalse(previous_hidden_states.requires_grad)
                feedback_embeddings = torch.nn.functional.layer_norm(
                    previous_hidden_states, (model.config.n_embd,)
                )
                torch.testing.assert_close(calls[1][0], inputs + feedback_embeddings)
            hidden_states = calls[-1][1]
            expected = torch.nn.functional.cross_entropy(
                model.lm_head(hidden_states[masked]),
                batch.target_ids[masked],
                reduction="none",
            )
            torch.testing.assert_close(value, (expected * weights[masked]).sum())
            value.backward()
            grad = model.mask_embedding.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm(), 0)

    @torch.no_grad()
    def test_sampling(self) -> None:
        """Start masked and carry the actual preceding hidden state between steps."""
        for feedback, probability in (
            ("none", 1.0),
            ("hidden_states", 0.0),
            ("hidden_states", 0.5),
        ):
            model = make_model(probability, feedback=feedback).eval()
            calls = []

            def capture(module, args, output, calls=calls):
                calls.append((args[0], output))

            model.transformer.register_forward_hook(capture)
            result = denoise(model, 8, 1.0)
            self.assertEqual(len(calls), 6)
            final_embeddings = model.token_embedding(result)
            for i, (inputs, _) in enumerate(calls):
                if feedback == "hidden_states" and i:
                    inputs = inputs - torch.nn.functional.layer_norm(
                        calls[i - 1][1], (model.config.n_embd,)
                    )
                masked = torch.isclose(inputs, model.mask_embedding, atol=1e-6).all(
                    dim=-1
                )
                self.assertTrue((masked.sum(1) == 6 - i).all())
                torch.testing.assert_close(inputs[~masked], final_embeddings[~masked])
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

    def test_checkpoint_and_weight_tying(self) -> None:
        """Reload the input-only mask and keep shared weights across conversions."""
        ids = torch.tensor([[264, 260, 264]])
        for tied in (True, False):
            config = make_model(0.5).config.model_copy(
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
