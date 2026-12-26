"""Construct the model selected by the training preset or checkpoint."""

from silt.config import MaskedDiffusionConfig, ModelSettings
from silt.models.attention import FullAttention
from silt.models.autoregressive import LanguageModel, Transformer
from silt.models.masked_diffusion import MaskedDiffusionModel
from silt.models.transformer import TransformerBlock

__all__ = [
    "FullAttention",
    "LanguageModel",
    "MaskedDiffusionModel",
    "Transformer",
    "TransformerBlock",
    "build_model",
]


def build_model(
    config: ModelSettings, *, vocab_size: int
) -> LanguageModel | MaskedDiffusionModel:
    """Use the fitted tokenizer size for both input and output tables."""
    if isinstance(config, MaskedDiffusionConfig):
        return MaskedDiffusionModel(config, vocab_size=vocab_size)
    return LanguageModel(config, vocab_size=vocab_size)
