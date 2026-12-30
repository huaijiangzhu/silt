"""Training objectives, validation, and language model checkpoints."""

import argparse
import io
import json
import math
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lance
import pyarrow as pa
import torch
from safetensors import safe_open
from torch.nn.attention.flex_attention import create_mask

from benchmarks.attention import batched_causal_logits
from silt.checkpoint import CheckpointManager
from silt.config import MaskedBlockDenoisingConfig, ModelConfig, TrainingConfig
from silt.generate import sample
from silt.models import LanguageModel
from silt.objectives import MaskedBlockDenoising, NextTokenPrediction
from silt.objectives.attention_masks import (
    build_next_token_positions_and_attention_mask,
)
from silt.tokenizers import UnicodeBPE
from silt.train import train
from tests import TINY_CONFIG_PATH, make_test_batch, requires_cuda, train_test_tokenizer


def make_model() -> LanguageModel:
    """Build a tiny language model with two attention layers and all byte IDs."""
    config = ModelConfig(
        n_layer=2,
        n_head=2,
        n_embd=32,
        context_length=12,
        dropout=0,
    )
    return LanguageModel(config, vocab_size=264).eval()


class ObjectivesTest(unittest.TestCase):
    """Check that training-only parameters stay out of validation and generation."""

    def test_packed_causality(self) -> None:
        """Restart RoPE and causal visibility at each boundary, including singletons."""
        batch = make_test_batch(
            [torch.tensor([1, 4, 2]), torch.tensor([1, 5, 6, 2]), torch.tensor([1, 2])]
        )
        # Materialize the actual FlexAttention predicate as a dense CPU mask.
        with patch(
            "silt.objectives.attention_masks.compiled_create_block_mask", create_mask
        ):
            positions, allowed = build_next_token_positions_and_attention_mask(batch)
        self.assertEqual(positions.tolist(), [0, 1, 0, 1, 2, 0])
        expected = torch.block_diag(
            *(torch.ones(n, n, dtype=torch.bool).tril() for n in (2, 3, 1))
        )
        torch.testing.assert_close(allowed[0, 0], expected)

    @requires_cuda
    def test_causal_validation_nll(self) -> None:
        """Match per-sample AR scores and reject leakage from later tokens within a block."""
        model = make_model().cuda()
        samples = [torch.tensor([1, 260, 261, 262, 263, 2]), torch.tensor([1, 261, 2])]
        batch = make_test_batch(samples).to("cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            objective = NextTokenPrediction(model)
            actual = objective(batch)
            logits = objective.prediction_logits(batch)
            batch.input_ids[2] = 263
            new_logits = objective.prediction_logits(batch)
            torch.testing.assert_close(logits[:2], new_logits[:2])
            reference = torch.cat(
                [
                    batched_causal_logits(model, sample[None, :-1].cuda())[0]
                    for sample in samples
                ]
            )
            expected = torch.nn.functional.cross_entropy(
                reference, batch.target_ids, reduction="sum"
            )
        torch.testing.assert_close(logits, reference, atol=0.02, rtol=0.05)
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.005)

    @requires_cuda
    def test_width_one_matches_next_token_prediction(self) -> None:
        """All width-one draws give the same NLL and gradients as pure AR."""
        model = make_model().cuda()
        mixed = MaskedBlockDenoising(
            model, MaskedBlockDenoisingConfig(block_sizes=(1, 4), noise_seed=0)
        )
        batch = make_test_batch(
            [torch.tensor([1, 260, 261, 2]), torch.tensor([262, 2])]
        )
        with (
            patch(
                "silt.objectives.masked_block_denoising.sample_block_sizes",
                return_value=torch.ones(2, dtype=torch.long),
            ),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            causal_loss = NextTokenPrediction(model)(batch)
            mixed_loss = mixed(batch, batch_index=0)
        torch.testing.assert_close(mixed_loss, causal_loss)
        parameters = tuple(model.parameters())
        expected = torch.autograd.grad(causal_loss, parameters)
        *actual, mask_gradient = torch.autograd.grad(
            mixed_loss, (*parameters, mixed.mask_embedding)
        )
        torch.testing.assert_close(actual, list(expected), atol=0.02, rtol=0.05)
        self.assertEqual(mask_gradient.count_nonzero().item(), 0)

    @requires_cuda
    def test_no_masks(self) -> None:
        """An entirely clean minibatch has a differentiable zero loss."""
        objective = MaskedBlockDenoising(
            make_model(), MaskedBlockDenoisingConfig(block_sizes=(4,), noise_seed=0)
        ).cuda()
        samples = [torch.tensor([1, 260, 2])]
        with (
            patch(
                "silt.objectives.masking.sample_timesteps",
                return_value=torch.tensor([1e-6]),
            ),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            loss = objective(make_test_batch(samples), batch_index=0)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertEqual(objective.mask_embedding.grad.norm().item(), 0)

    def test_training_only_mask_embedding(self) -> None:
        """Train the mask vector without growing the vocabulary or exporting it."""
        tokenizer = UnicodeBPE(list("abcd"), [])
        batch = make_test_batch([torch.tensor(tokenizer.encode("ab"))])
        for tied in (True, False):
            with self.subTest(tied=tied), TemporaryDirectory() as tmp:
                preset = json.loads(TINY_CONFIG_PATH.read_text())
                preset["objective"] = {
                    "type": "masked_block_denoising",
                    "block_sizes": [1, 4],
                    "noise_seed": 45,
                }
                preset["model"]["tie_word_embeddings"] = tied
                config = TrainingConfig.model_validate(preset)
                model = LanguageModel(config.model, vocab_size=tokenizer.vocab_size)
                objective = MaskedBlockDenoising(model, config.objective)
                self.assertEqual(
                    set(objective.parameters()),
                    set(model.parameters()) | {objective.mask_embedding},
                )
                optimizer = torch.optim.SGD(objective.parameters(), lr=0.1)
                before = objective.mask_embedding.detach().clone()
                # Isolate the embedding and projection on CPU. Packed attention runs on CUDA.
                with (
                    patch.object(
                        model.transformer,
                        "forward",
                        side_effect=lambda inputs, **_: inputs,
                    ),
                    patch(
                        "silt.objectives.attention_masks.compiled_create_block_mask",
                        create_mask,
                    ),
                    patch(
                        "silt.objectives.masked_block_denoising.sample_block_sizes",
                        return_value=torch.tensor([4]),
                    ),
                    patch(
                        "silt.objectives.masking.sample_timesteps",
                        return_value=torch.ones(1),
                    ),
                ):
                    objective(batch, batch_index=0).backward()
                optimizer.step()
                self.assertFalse(torch.equal(before, objective.mask_embedding))
                run = Path(tmp) / "run"
                store = CheckpointManager.create(run, config, tokenizer, {})
                store.save_model(model, name="best", step=1)
                with safe_open(
                    run / "checkpoints/best.safetensors", framework="pt"
                ) as file:
                    keys = file.keys()
                    self.assertNotIn("mask_embedding", keys)
                    self.assertEqual("lm_head.weight" in keys, not tied)
                (run / "config.json").write_text(json.dumps({"model": preset["model"]}))
                clone = CheckpointManager(run).load_model().eval()
                ids = batch.input_ids[None]
                self.assertEqual(
                    batched_causal_logits(clone, ids).shape[-1], tokenizer.vocab_size
                )
                torch.testing.assert_close(
                    batched_causal_logits(clone, ids),
                    batched_causal_logits(model.eval(), ids),
                )
                self.assertIs(
                    clone.lm_head.weight is clone.token_embedding.weight, tied
                )

    @requires_cuda
    def test_training_and_reload(self) -> None:
        """Select a mixed checkpoint by AR NLL and report its perplexity."""
        preset = json.loads(TINY_CONFIG_PATH.read_text())
        preset["objective"] = {
            "type": "masked_block_denoising",
            "block_sizes": [1, 4, 8],
            "noise_seed": 45,
        }
        preset["max_training_tokens"] = 256
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, run = root / "data.lance", root / "run"
            texts = [f"今天 {i}！😂" for i in range(32)]
            lance.write_dataset(
                pa.table(
                    {
                        "source": ["a"] * 32,
                        "text": texts,
                        "source_split": pa.nulls(len(texts), pa.string()),
                    }
                ),
                str(path),
            )
            preset["tokenizer"] = train_test_tokenizer(path)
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
                    )
                )
            last = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
            self.assertEqual(last["objective"], "masked_block_denoising")
            metadata = json.loads((run / "metadata.json").read_text())
            self.assertEqual(
                metadata["training_params"] - metadata["params"],
                preset["model"]["n_embd"],
            )
            self.assertAlmostEqual(last["val_perplexity"], math.exp(last["val_loss"]))
            for name in ("best", "last"):
                self.assertEqual(len(sample(run, 8, checkpoint=name)), 8)
