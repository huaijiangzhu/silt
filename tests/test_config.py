import json
import unittest
from pathlib import Path

from pydantic import ValidationError

from silt.config import (
    CheckpointInitialization,
    MaskedBlockDenoisingConfig,
    ModelConfig,
    NextTokenPredictionConfig,
    RandomInitialization,
    TrainingConfig,
)
from tests import TINY_CONFIG_PATH


class ConfigTest(unittest.TestCase):
    """Validate presets and sampling settings."""

    def test_presets(self) -> None:
        """Check presets and reject invalid model and split settings."""
        directory = Path(__file__).resolve().parents[1] / "configs"
        for path in (
            directory / "autoregressive.json",
            directory / "mixed_block_diffusion.json",
            TINY_CONFIG_PATH,
        ):
            config = TrainingConfig.model_validate_json(path.read_text())
            self.assertEqual(
                config.model_dump(mode="json"), json.loads(path.read_text())
            )
            self.assertEqual(config.precision, "bf16")
            expected = (
                MaskedBlockDenoisingConfig
                if path.stem == "mixed_block_diffusion"
                else NextTokenPredictionConfig
            )
            self.assertIsInstance(config.objective, expected)
            values = config.model_dump()
            values["model"]["n_head"] = 3
            with self.assertRaises(ValidationError):
                TrainingConfig.model_validate(values)

    def test_initialization(self) -> None:
        """Only checkpoint initialization selects a run and snapshot."""
        settings = json.loads(TINY_CONFIG_PATH.read_text())
        settings.pop("initialization")
        config = TrainingConfig.model_validate(settings)
        self.assertIsInstance(config.initialization, RandomInitialization)
        source = {"type": "checkpoint", "run": "runs/base"}
        config = TrainingConfig.model_validate({**settings, "initialization": source})
        self.assertEqual(
            config.initialization,
            CheckpointInitialization(run=Path("runs/base"), checkpoint="best"),
        )
        for invalid in (
            {"type": "random", "run": "runs/base"},
            {"type": "checkpoint"},
            {**source, "checkpoint": "../other"},
            {**source, "type": "resume"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                TrainingConfig.model_validate({**settings, "initialization": invalid})

    def test_cuda_graph_requires_fixed_shape_training(self) -> None:
        """Reject dynamic denoising batches and non-boolean execution settings."""
        settings = json.loads(TINY_CONFIG_PATH.read_text())
        settings["use_cuda_graph"] = True
        self.assertTrue(TrainingConfig.model_validate(settings).use_cuda_graph)
        with self.assertRaisesRegex(ValidationError, "use_cuda_graph"):
            TrainingConfig.model_validate({**settings, "use_cuda_graph": "false"})
        settings["objective"] = {
            "type": "masked_block_denoising",
            "block_sizes": [1, 4],
            "noise_seed": 45,
        }
        with self.assertRaisesRegex(ValidationError, "next_token_prediction"):
            TrainingConfig.model_validate(settings)

    def test_training_seeds(self) -> None:
        """Require an explicit integer seed for every training stream."""
        preset = json.loads(TINY_CONFIG_PATH.read_text())
        seeds = preset["seeds"]
        for name in seeds:
            for invalid in (None, True, -1, 2**63, "42"):
                with (
                    self.subTest(name=name, value=invalid),
                    self.assertRaises(ValidationError),
                ):
                    TrainingConfig.model_validate(
                        {**preset, "seeds": {**seeds, name: invalid}}
                    )
            with self.subTest(missing=name), self.assertRaises(ValidationError):
                TrainingConfig.model_validate(
                    {**preset, "seeds": {k: v for k, v in seeds.items() if k != name}}
                )

    def test_training_steps(self) -> None:
        """Bound read-ahead by the final complete batch even for short runs."""
        preset = json.loads(TINY_CONFIG_PATH.read_text())
        size = preset["tokens_per_batch"]
        for budget, steps in ((1, 1), (size, 1), (size + 1, 2), (2 * size, 2)):
            config = TrainingConfig.model_validate(
                {**preset, "max_training_tokens": budget}
            )
            self.assertEqual(config.training_steps, steps)

    def test_tokenization_settings(self) -> None:
        """Both the worker budget and documents per task are positive integers."""
        preset = json.loads(TINY_CONFIG_PATH.read_text())
        for key in ("tokenization_workers", "documents_per_tokenization_batch"):
            for invalid in (-1, 0, True, 1.5, "2"):
                with (
                    self.subTest(key=key, invalid=invalid),
                    self.assertRaises(ValidationError),
                ):
                    TrainingConfig.model_validate({**preset, key: invalid})

    def test_prefetch_depth(self) -> None:
        """Allow synchronous loading or an integer number of tasks ahead."""
        preset = json.loads(TINY_CONFIG_PATH.read_text())
        for depth in (0, 1, 2):
            TrainingConfig.model_validate({**preset, "prefetch_depth": depth})
        for invalid in (-1, False, 0.5, "2"):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                TrainingConfig.model_validate({**preset, "prefetch_depth": invalid})

    def test_split_policy(self) -> None:
        """Only random holdouts take a fraction and dedicated seed."""
        preset = json.loads(TINY_CONFIG_PATH.read_text())
        random = preset["split"]
        predefined = {"type": "predefined"}
        for split in (predefined, random, {**predefined, "unassigned": random}):
            TrainingConfig.model_validate({**preset, "split": split})
        for split in (
            {"type": "unknown"},
            {**predefined, "validation_fraction": 0.1},
            {**predefined, "unassigned": predefined},
            {**random, "seed": -1},
            {**random, "validation_fraction": 0},
            {**random, "validation_fraction": 1},
            {"type": "random", "validation_fraction": 0.1},
        ):
            with self.subTest(split=split), self.assertRaises(ValidationError):
                TrainingConfig.model_validate({**preset, "split": split})

    def test_target_budget(self) -> None:
        """Only shifted AR can predict a target from the last input position."""
        preset = json.loads(TINY_CONFIG_PATH.read_text())
        context = preset["model"]["context_length"]
        preset["tokens_per_batch"] = context
        config = TrainingConfig.model_validate(preset)
        self.assertEqual(config.max_targets_per_sample, context)
        preset["objective"] = {
            "type": "masked_block_denoising",
            "block_sizes": [1, 4],
            "noise_seed": 45,
        }
        config = TrainingConfig.model_validate(preset)
        self.assertEqual(config.max_targets_per_sample, context - 1)

    def test_batch_budget_is_independent_of_context(self) -> None:
        """Allow any positive integer target budget for either objective."""
        preset = json.loads(TINY_CONFIG_PATH.read_text())
        preset["model"]["context_length"] = 32
        for objective in (
            {"type": "next_token_prediction"},
            {
                "type": "masked_block_denoising",
                "noise_seed": 45,
                "block_sizes": [1, 4],
            },
        ):
            preset["objective"] = objective
            with self.subTest(objective=objective["type"]):
                for budget in (1, 31, 33, 95, 96):
                    config = TrainingConfig.model_validate(
                        {**preset, "tokens_per_batch": budget}
                    )
                    self.assertEqual(config.tokens_per_batch, budget)
                for budget in (0, -1, 1.5, True):
                    with self.assertRaisesRegex(ValidationError, "tokens_per_batch"):
                        TrainingConfig.model_validate(
                            {**preset, "tokens_per_batch": budget}
                        )

    def test_rotary_settings(self) -> None:
        """Require channel pairs within each head and a valid frequency base."""
        with self.assertRaisesRegex(ValidationError, "even attention head"):
            ModelConfig(n_layer=1, n_head=2, n_embd=6, context_length=8, dropout=0)
        config = ModelConfig(n_layer=1, n_head=2, n_embd=8, context_length=8, dropout=0)
        self.assertEqual(config.rope_theta, 10_000)
        for theta in (None, "100", 0, 1, float("inf"), float("nan")):
            with self.subTest(theta=theta), self.assertRaises(ValidationError):
                ModelConfig.model_validate({**config.model_dump(), "rope_theta": theta})

    def test_objective_config(self) -> None:
        """Keep objective-specific options out of the model and the AR path."""
        preset = json.loads(TINY_CONFIG_PATH.read_text())
        ar = TrainingConfig.model_validate(preset)
        mixed = {
            "type": "masked_block_denoising",
            "block_sizes": [1, 4, 8],
            "noise_seed": 45,
        }
        config = TrainingConfig.model_validate({**preset, "objective": mixed})
        self.assertEqual(config.model, ar.model)
        self.assertIsInstance(config.objective, MaskedBlockDenoisingConfig)
        with self.assertRaises(ValidationError):
            config.objective.block_sizes = (1, 2)
        for objective in (
            {},
            {"type": "unknown"},
            {**mixed, "type": "next_token_prediction"},
            {"type": "masked_block_denoising", "block_sizes": [1, 4]},
            {**mixed, "noise_seed": -1},
            {**mixed, "noise_seed": True},
            *(
                {**mixed, "block_sizes": widths}
                for widths in ([], [1], [1, 1, 4], [0, 4], [True, 4], [1, 3], [1, "4"])
            ),
        ):
            with self.subTest(objective=objective), self.assertRaises(ValidationError):
                TrainingConfig.model_validate({**preset, "objective": objective})
        for setting in ({"type": "autoregressive"}, {"block_sizes": [1, 4]}):
            with self.subTest(setting=setting), self.assertRaises(ValidationError):
                ModelConfig.model_validate({**preset["model"], **setting})

    def test_require_tokenizer_path(self) -> None:
        """Require a directory path and reject inline training settings."""
        settings = json.loads(TINY_CONFIG_PATH.read_text())
        settings.pop("tokenizer")
        with self.assertRaises(ValidationError):
            TrainingConfig.model_validate(settings)
        settings["tokenizer"] = {
            "type": "unicode_bpe",
            "vocab_size": 4096,
            "character_coverage": 0.99,
        }
        with self.assertRaises(ValidationError):
            TrainingConfig.model_validate(settings)

    def test_reject_obsolete_sampling_settings(self) -> None:
        """Do not silently change how a run with old selection rules is sampled."""
        preset = json.loads(TINY_CONFIG_PATH.read_text())
        with self.assertRaises(ValidationError):
            TrainingConfig.model_validate(
                {**preset, "document_selection": {"default": {"type": "all"}}}
            )
        preset["seeds"]["data_loader"] = 1
        with self.assertRaises(ValidationError):
            TrainingConfig.model_validate(preset)

    def test_mixture_settings(self) -> None:
        """Allow any finite positive relative weight for a source."""
        values = json.loads(TINY_CONFIG_PATH.read_text())
        config = TrainingConfig.model_validate(values)
        self.assertEqual(config.token_mixture, {})
        weights = {"a": 3, "b": 7}
        weighted = TrainingConfig.model_validate({**values, "token_mixture": weights})
        self.assertEqual(weighted.token_mixture, weights)
        for value in (0, -1, True, float("inf"), float("nan")):
            with self.assertRaises(ValidationError):
                TrainingConfig.model_validate({**values, "token_mixture": {"a": value}})
