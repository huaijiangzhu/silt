"""Construct the model selected by the training preset or checkpoint."""

from silt.config import DiffusionConfig, ModelSettings
from silt.models.attention import FullAttention
from silt.models.autoregressive import LanguageModel, Transformer
from silt.models.diffusion import DiffusionModel
from silt.models.transformer import TransformerBlock

__all__ = [
    "DiffusionModel",
    "FullAttention",
    "LanguageModel",
    "Transformer",
    "TransformerBlock",
    "build_model",
]


def build_model(
    config: ModelSettings, *, vocab_size: int
) -> LanguageModel | DiffusionModel:
    """Use the fitted tokenizer size for both input and output tables."""
    if isinstance(config, DiffusionConfig):
        return DiffusionModel(config, vocab_size=vocab_size)
    return LanguageModel(config, vocab_size=vocab_size)
