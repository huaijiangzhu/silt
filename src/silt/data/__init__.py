"""Public dataset and batching interfaces."""

from silt.data.collator import build_next_token_batch
from silt.data.dataset import DocumentDataset, MixtureDataset, PackedDataset
from silt.data.diffusion import DenoisingBatch
from silt.data.packing import PackedBatch, SequencePacking
from silt.data.sampler import ShuffledDocumentSampler

type ModelBatch = PackedBatch | DenoisingBatch

__all__ = [
    "DocumentDataset",
    "MixtureDataset",
    "ModelBatch",
    "PackedBatch",
    "PackedDataset",
    "SequencePacking",
    "ShuffledDocumentSampler",
    "build_next_token_batch",
]
