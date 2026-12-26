"""Check the uniform forward process, posterior and blockwise generation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from silt.checkpoint import CheckpointManager
from silt.config import BlockDiffusionConfig, TrainingConfig
from silt.data import collate_packed_batch
from silt.diffusion import denoising_loss
from silt.inference.diffusion import denoise
from silt.inference.uniform import reverse_probabilities
from silt.models import DiffusionModel
from silt.tokenizers import UnicodeBPE


def make_uniform_model() -> DiffusionModel:
    """Build an unambiguous vocabulary with four non-byte pieces."""
    config = BlockDiffusionConfig(
        n_layer=2,
        n_head=2,
        n_embd=16,
        context_length=12,
        dropout=0,
        tokens_per_block=4,
        noise_type="uniform",
    )
    return DiffusionModel(config, vocab_size=264).eval()


class UniformDiffusionTest(unittest.TestCase):
    """Cross-check against tiny, directly enumerated cases."""

    def test_paired_noise_stream(self) -> None:
        """Switching noise type keeps the next block's random draws aligned."""
        uniform = make_uniform_model()
        masked = DiffusionModel(
            uniform.config.model_copy(update={"noise_type": "masked"}), vocab_size=264
        ).eval()
        streams = [torch.Generator().manual_seed(45) for _ in range(2)]
        for size in (1, 4, 7, 11):
            batch = collate_packed_batch([torch.tensor([1] + [260] * size + [2])])
            for model, rng in zip((masked, uniform), streams, strict=True):
                denoising_loss(model, batch, rng)
            torch.testing.assert_close(streams[0].get_state(), streams[1].get_state())

    def test_reverse_transition(self) -> None:
        """Enumerate the forward chain and use Bayes' rule for a tiny vocabulary."""
        clean = torch.tensor([[0.2, 0.7, 0.1], [0.4, 0.4, 0.2]], dtype=torch.float64)
        noisy = torch.tensor([1, 2])

        def kernel(p):
            return (1 - p) * torch.eye(3, dtype=torch.float64) + p / 3

        for t, s in [(1, 0.75), (0.75, 0.5), (0.5, 0.01), (0.25, 0)]:
            expected = []
            for posterior, observed in zip(clean, noisy):
                joint = kernel(s) * kernel((t - s) / (1 - s))[:, observed]
                expected.append(posterior @ (joint / joint.sum(1, keepdim=True)))
            actual = reverse_probabilities(clean, noisy, t, s)
            torch.testing.assert_close(actual, torch.stack(expected))
            torch.testing.assert_close(
                actual.sum(-1), torch.ones_like(noisy, dtype=actual.dtype)
            )
        with self.assertRaises(ValueError):
            reverse_probabilities(clean, noisy, 0.5, 0.5)

    def test_block_corruption(self) -> None:
        """Clean prefix gets time zero. Only genuine targets have loss."""
        model = make_uniform_model()
        batch = collate_packed_batch([torch.tensor([1, 260, 261, 262, 263, 260, 2])])
        inputs = []
        model.transformer.register_forward_pre_hook(
            lambda module, args: inputs.append(args[0])
        )
        loss = denoising_loss(model, batch, torch.Generator().manual_seed(51))
        rng = torch.Generator().manual_seed(51)
        t = 1 - torch.rand(2, generator=rng)
        change = torch.rand(2, 4, generator=rng) < t[:, None]
        change[1, 2:] = True
        noise = torch.randint(264, (2, 4), generator=rng)
        clean = torch.tensor([[260, 261, 262, 263], [260, 2, 264, 264]])
        expected = torch.where(change, noise, clean)
        ids = torch.cat([expected.flatten(), clean[0]])
        times = torch.cat([t.repeat_interleave(4), torch.zeros(4)])
        torch.testing.assert_close(
            inputs[0],
            model.token_embedding(ids) + times[:, None] * model.timestep_embedding,
        )
        first = model(ids[None, :4], timesteps=times[None, :4])[0]
        indices = [8, 9, 10, 11, 4, 5, 6, 7]
        last = model(ids[None, indices], timesteps=times[None, indices])[0, 4:6]
        ref = torch.nn.functional.cross_entropy(
            torch.cat([first, last]), batch.target_ids, reduction="sum"
        )
        torch.testing.assert_close(loss, ref)
        loss.backward()
        self.assertGreater(model.timestep_embedding.grad.norm().item(), 0)
        with self.assertRaisesRegex(ValueError, "timestep"):
            model(ids[None, :4])

    @torch.no_grad()
    def test_generation_and_reload(self) -> None:
        """Start from uniform noise, revisit the block, and freeze clean prefixes."""
        model = make_uniform_model()
        config = TrainingConfig.model_validate_json(
            (Path(__file__).parents[1] / "configs/block_diffusion.json").read_text()
        )
        config.model = model.config
        tok = UnicodeBPE(list("abcd"), [])
        with TemporaryDirectory() as tmp:
            manager = CheckpointManager.create(Path(tmp) / "run", config, tok, {})
            manager.save_model(model, name="last", step=1)
            model = CheckpointManager(Path(tmp) / "run").load_model("last").eval()
        with torch.random.fork_rng():
            torch.manual_seed(42)
            rows = denoise(model, 64, 0.85)
        for row in rows.tolist():
            tok.decode(row)
        calls = []

        def capture(module, args):
            calls.append(args[0].clone())

        model.token_embedding.register_forward_pre_hook(capture)

        def force_logits(module, args, out):
            logits = torch.full_like(out, -torch.inf)
            logits[:, :, 260] = 0
            if len(calls) == 8:
                logits[:, 1, 260] = -torch.inf
                logits[:, 1, 2] = 0
            return logits

        inputs = []
        model.transformer.register_forward_pre_hook(
            lambda module, args: inputs.append(args[0])
        )
        model.lm_head.register_forward_hook(force_logits)
        rows = denoise(model, 3, 0.85)
        self.assertEqual(rows.tolist(), [[260] * 5 + [2, 0, 0]] * 3)
        self.assertEqual(len(calls), 8)
        for i, (ids, embeddings) in enumerate(zip(calls, inputs, strict=True)):
            self.assertTrue((ids[:, :-4] == 260).all())
            expected = model.token_embedding.weight[ids]
            expected[:, -4:] += (1 - (i % 4) / 4) * model.timestep_embedding
            torch.testing.assert_close(embeddings, expected)
