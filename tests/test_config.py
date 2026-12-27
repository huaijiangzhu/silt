import json
import unittest
from pathlib import Path

from pydantic import ValidationError

from silt.config import AutoregressiveConfig, MixedBlockDiffusionConfig, TrainingConfig


class ConfigTest(unittest.TestCase):
    """Validate presets and sampling settings."""

    def test_presets(self) -> None:
        """Check presets and reject invalid model and split settings."""
        for name in (
            "default",
            "tiny",
            "width128",
            "mixed128",
            "mixed_block_diffusion",
        ):
            path = Path(__file__).resolve().parents[1] / "configs" / f"{name}.json"
            config = TrainingConfig.model_validate_json(path.read_text())
            self.assertEqual(
                config.model_dump(mode="json"), json.loads(path.read_text())
            )
            self.assertEqual(config.precision, "bf16")
            values = config.model_dump()
            with self.assertRaises(ValidationError):
                TrainingConfig.model_validate({**values, "validation_fraction": 1})
            values["model"]["n_head"] = 3
            with self.assertRaises(ValidationError):
                TrainingConfig.model_validate(values)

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
        path = Path(__file__).resolve().parents[1] / "configs/tiny.json"
        preset = json.loads(path.read_text())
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

    def test_require_bpe(self) -> None:
        """Reject character training and missing tokenizer settings."""
        path = Path(__file__).resolve().parents[1] / "configs/default.json"
        settings = json.loads(path.read_text())
        settings.pop("tokenizer")
        with self.assertRaises(ValidationError):
            TrainingConfig.model_validate(settings)
        settings["tokenizer"] = {"type": "character"}
        with self.assertRaises(ValidationError):
            TrainingConfig.model_validate(settings)

    def test_mixture_settings(self) -> None:
        """Reject weights outside the range for independent document draws."""
        path = Path(__file__).resolve().parents[1] / "configs/default.json"
        values = json.loads(path.read_text())
        config = TrainingConfig.model_validate(values)
        self.assertEqual(config.frequency_exponent, 0)
        self.assertEqual(config.source_weights, {})
        for value in (-0.1, 1.1):
            with self.assertRaises(ValidationError):
                TrainingConfig.model_validate({**values, "frequency_exponent": value})
        for value in (0, -1, 1.5, float("nan")):
            with self.assertRaises(ValidationError):
                TrainingConfig.model_validate(
                    {**values, "source_weights": {"a": value}}
                )
