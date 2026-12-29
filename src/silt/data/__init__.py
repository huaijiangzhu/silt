"""Public dataset and batching interfaces."""

from silt.data.collator import build_next_token_batch
from silt.data.dataset import DocumentDataset, GroupStream
from silt.data.diffusion import DenoisingBatch
from silt.data.packing import PackedBatch, SequencePacking, pack_sequences
from silt.data.sampler import mix_datasets, sample_documents

type ModelBatch = PackedBatch | DenoisingBatch

__all__ = [
    "DocumentDataset",
    "GroupStream",
    "ModelBatch",
    "PackedBatch",
    "SequencePacking",
    "build_next_token_batch",
    "mix_datasets",
    "pack_sequences",
    "sample_documents",
]
