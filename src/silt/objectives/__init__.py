"""Training objectives that share a language model and produce summed losses."""

from silt.objectives.masked_block_denoising import MaskedBlockDenoising
from silt.objectives.next_token_prediction import NextTokenPrediction

__all__ = ["MaskedBlockDenoising", "NextTokenPrediction"]
