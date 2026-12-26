"""Construct the model selected by the training preset or checkpoint."""

from silt.config import BlockDiffusionConfig, DiffusionConfig, ModelSettings
from silt.models.attention import FullAttention
from silt.models.autoregressive import AutoregressiveModel
from silt.models.diffusion import DiffusionModel
from silt.models.transformer import Transformer, TransformerBlock

type LanguageModel = AutoregressiveModel | DiffusionModel

__all__ = [
    "AutoregressiveModel",
    "DiffusionModel",
    "FullAttention",
    "LanguageModel",
    "Transformer",
    "TransformerBlock",
    "build_model",
]


def build_model(config: ModelSettings, *, vocab_size: int) -> LanguageModel:
    """Use the fitted tokenizer size for both input and output tables."""
    if isinstance(config, (DiffusionConfig, BlockDiffusionConfig)):
        return DiffusionModel(config, vocab_size=vocab_size)
    return AutoregressiveModel(config, vocab_size=vocab_size)
