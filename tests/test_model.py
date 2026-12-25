import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from config import LanguageModelConfig
from model import LanguageModel
from tokenizer import SpecialToken
from train import loss


class LanguageModelTest(unittest.TestCase):
    """Check causal predictions, gradients and checkpoint compatibility."""

    def test_causality_padding_and_checkpoint(self) -> None:
        """Load legacy block_size metadata and verify causal logits and loss."""
        config = LanguageModelConfig.model_validate(
            {
                "n_layer": 2,
                "n_head": 2,
                "n_embd": 16,
                "block_size": 8,
                "dropout": 0.0,
                "vocab_size": 10,
            }
        )
        model = LanguageModel(config)
        x = torch.tensor([[SpecialToken.BOS, 4, 5], [SpecialToken.BOS, 4, 6]])
        y = torch.tensor([[4, 5, SpecialToken.EOS], [4, 6, SpecialToken.EOS]])
        torch.testing.assert_close(model(x)[0, :2], model(x)[1, :2])

        def padded(a: torch.Tensor) -> torch.Tensor:
            """Append two padding positions."""
            return torch.nn.functional.pad(a, (0, 2), value=SpecialToken.PAD)

        torch.testing.assert_close(loss(model, x, y), loss(model, padded(x), padded(y)))
        loss(model, x, y).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.safetensors"
            save_file(model.state_dict(), path)
            clone = LanguageModel(config)
            clone.load_state_dict(load_file(path))
            torch.testing.assert_close(model(x), clone(x))
