import json
import unittest
from pathlib import Path

from pydantic import ValidationError

from silt.config import AutoregressiveConfig, MixedBlockDiffusionConfig, TrainingConfig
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
            if path != TINY_CONFIG_PATH:
                self.assertEqual(config.model.type, path.stem)
            values = config.model_dump()
            values["model"]["n_head"] = 3
            with self.assertRaises(ValidationError):
                TrainingConfig.model_validate(values)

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

    def test_prefetch_depth(self) -> None:
        """Allow synchronous loading or an integer number of batches ahead."""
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
        self.assertEqual(config.model.max_targets_per_sample, context)
        preset["model"].update(
            type="mixed_block_diffusion",
            tokens_per_block=4,
            training_block_sizes=[1, 4],
        )
        config = TrainingConfig.model_validate(preset)
        self.assertEqual(config.model.max_targets_per_sample, context - 1)

    def test_batch_budget_is_independent_of_context(self) -> None:
        """Allow any positive integer target budget for either objective."""
        preset = json.loads(TINY_CONFIG_PATH.read_text())
        preset["model"]["context_length"] = 32
        for objective in (
            {"type": "autoregressive"},
            {
                "type": "mixed_block_diffusion",
                "tokens_per_block": 4,
                "training_block_sizes": [1, 4],
            },
        ):
            preset["model"].update(objective)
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
            AutoregressiveConfig(
                n_layer=1, n_head=2, n_embd=6, context_length=8, dropout=0
            )
        config = AutoregressiveConfig(
            n_layer=1, n_head=2, n_embd=8, context_length=8, dropout=0
        )
        self.assertEqual(config.rope_theta, 10_000)
        for theta in (None, "100", 0, 1, float("inf"), float("nan")):
            with self.subTest(theta=theta), self.assertRaises(ValidationError):
                AutoregressiveConfig.model_validate(
                    {**config.model_dump(), "rope_theta": theta}
                )

    def test_model_types(self) -> None:
        """Require a known model tag and validate only its own options."""
        preset = json.loads(TINY_CONFIG_PATH.read_text())
        self.assertIsInstance(
            TrainingConfig.model_validate(preset).model, AutoregressiveConfig
        )
        model = preset["model"]
        model.update(tokens_per_block=4, training_block_sizes=[1, 4, 8])
        with self.assertRaises(ValidationError):
            TrainingConfig.model_validate(preset)
        model["type"] = "mixed_block_diffusion"
        config = TrainingConfig.model_validate(preset).model
        self.assertIsInstance(config, MixedBlockDiffusionConfig)
        with self.assertRaises(ValidationError):
            config.tokens_per_block = 8
        for invalid in (True, 0, "4", 4.0, 1, 2):
            with self.subTest(value=invalid), self.assertRaises(ValidationError):
                model["tokens_per_block"] = invalid
                TrainingConfig.model_validate(preset)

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

    def test_document_selection(self) -> None:
        """Parse duplicate selection separately for the default and each override."""
        preset = json.loads(TINY_CONFIG_PATH.read_text())
        self.assertEqual(
            TrainingConfig.model_validate(preset).document_selection.default.type, "all"
        )
        policy = preset["document_selection"]
        policy["by_source"] = {
            "chat": {"type": "downsample_duplicates", "exponent": 0.5}
        }
        parsed = TrainingConfig.model_validate(preset)
        self.assertEqual(parsed.model_dump(mode="json"), preset)
        for invalid in (
            {"type": "all", "exponent": 0.5},
            {"type": "downsample_duplicates"},
            {"type": "unknown"},
            *(
                {"type": "downsample_duplicates", "exponent": x}
                for x in (0, -1, True, "1", 1.1)
            ),
        ):
            policy["by_source"]["chat"] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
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
