"""Public document, sampling and batching interfaces."""

from silt.data.collator import build_next_token_batch
from silt.data.dataset import PackedDataset, pack_documents, tokenize_documents
from silt.data.diffusion import DenoisingBatch
from silt.data.packing import PackedBatch, SequencePacking, SourceGroup
from silt.data.sampler import ShuffledSampler, WeightedSampler

type ModelBatch = PackedBatch | DenoisingBatch

__all__ = [
    "ModelBatch",
    "PackedBatch",
    "PackedDataset",
    "SequencePacking",
    "ShuffledSampler",
    "SourceGroup",
    "WeightedSampler",
    "build_next_token_batch",
    "pack_documents",
    "tokenize_documents",
]
