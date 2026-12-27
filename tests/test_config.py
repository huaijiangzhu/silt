import json
import unittest
from pathlib import Path

from pydantic import ValidationError

from silt.config import AutoregressiveConfig, DiffusionConfig, TrainingConfig


class ConfigTest(unittest.TestCase):
    """Validate presets and sampling settings."""

    def test_presets(self) -> None:
        """Check presets and reject invalid model and split settings."""
        for name in (
            "default",
            "tiny",
            "tiny-bf16",
            "width128",
            "mixed128",
            "loopholing",
        ):
            path = Path(__file__).resolve().parents[1] / "configs" / f"{name}.json"
            config = TrainingConfig.model_validate_json(path.read_text())
            self.assertEqual(
                config.model_dump(mode="json"), json.loads(path.read_text())
            )
            values = config.model_dump()
            with self.assertRaises(ValidationError):
                TrainingConfig.model_validate({**values, "validation_fraction": 1})
            values["model"]["n_head"] = 3
            with self.assertRaises(ValidationError):
                TrainingConfig.model_validate(values)

    def test_rotary_head_width(self) -> None:
        """Only rotary positions require each head to have even width."""
        config = AutoregressiveConfig(
            n_layer=1, n_head=2, n_embd=6, context_length=8, dropout=0
        )
        self.assertEqual(config.position_embedding, "learned")
        with self.assertRaisesRegex(ValidationError, "even attention head"):
            AutoregressiveConfig.model_validate(
                {**config.model_dump(), "position_embedding": "rope"}
            )

    def test_rope_theta(self) -> None:
        """Resolve the base for older runs and catch unused or invalid settings."""
        settings = {
            "n_layer": 1,
            "n_head": 2,
            "n_embd": 8,
            "context_length": 8,
            "dropout": 0,
        }
        with self.assertRaisesRegex(ValidationError, "rope_theta"):
            AutoregressiveConfig(**settings, rope_theta=100)
        settings["position_embedding"] = "rope"
        self.assertEqual(AutoregressiveConfig(**settings).rope_theta, 10_000)
        for theta in (-1, 0, 1, float("inf"), float("nan")):
            with self.assertRaises(ValidationError):
                AutoregressiveConfig(**settings, rope_theta=theta)

    def test_model_types(self) -> None:
        """Require a known model tag and validate only its own options."""
        path = Path(__file__).resolve().parents[1] / "configs/tiny.json"
        preset = json.loads(path.read_text())
        self.assertIsInstance(
            TrainingConfig.model_validate(preset).model, AutoregressiveConfig
        )
        model = preset["model"]
        model.update(sample_length=8, loopholing={"self_conditioning_probability": 0.5})
        with self.assertRaises(ValidationError):
            TrainingConfig.model_validate(preset)
        model["type"] = "diffusion"
        self.assertIsInstance(
            TrainingConfig.model_validate(preset).model, DiffusionConfig
        )
        model["sample_length"] = model["context_length"] + 1
        with self.assertRaises(ValidationError):
            TrainingConfig.model_validate(preset)
        model.pop("sample_length")
        with self.assertRaises(ValidationError):
            TrainingConfig.model_validate(preset)

    def test_loopholing(self) -> None:
        """Allow plain diffusion and reject ambiguous or unsupported feedback."""
        path = Path(__file__).resolve().parents[1] / "configs/loopholing.json"
        model = json.loads(path.read_text())["model"]
        model.pop("loopholing")
        defaults = DiffusionConfig.model_validate(model).loopholing
        self.assertEqual(defaults.feedback, "none")
        self.assertEqual(defaults.self_conditioning_probability, 0.5)
        self.assertEqual(DiffusionConfig(**model, loopholing={}).loopholing, defaults)
        with self.assertRaises(ValidationError):
            DiffusionConfig(**model, self_conditioning_probability=0.5)
        for option in (
            None,
            {"self_conditioning_probability": 1.1},
            {"feedback": "expected_embeddings", "self_conditioning_probability": 0.5},
        ):
            with self.assertRaises(ValidationError):
                DiffusionConfig(**model, loopholing=option)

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
