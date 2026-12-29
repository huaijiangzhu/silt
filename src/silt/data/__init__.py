"""Public document, sampling and batching interfaces."""

from silt.data.collator import build_next_token_batch
from silt.data.dataset import PackedDataset, SampleReader, tokenize_documents
from silt.data.diffusion import DenoisingBatch
from silt.data.packing import PackedBatch, SequencePacking
from silt.data.sampler import ShuffledSampler, TokenBudgetSampler

type ModelBatch = PackedBatch | DenoisingBatch

__all__ = [
    "ModelBatch",
    "PackedBatch",
    "PackedDataset",
    "SampleReader",
    "SequencePacking",
    "ShuffledSampler",
    "TokenBudgetSampler",
    "build_next_token_batch",
    "tokenize_documents",
]
