"""Assemble model inputs from a batch of selected samples."""

from collections import Counter
from dataclasses import dataclass
from functools import cached_property

import torch

from silt.config import MixedBlockDiffusionConfig, ModelConfig
from silt.data.diffusion import DenoisingBatch, prepare_denoising_batch
from silt.data.packing import PackedBatch, build_sequence_packing

type ModelBatch = PackedBatch | DenoisingBatch
type SourceGroup = tuple[str, list[torch.Tensor]]


def collate_packed_batch(
    samples: list[torch.Tensor], *, tokens_by_source: dict[str, int] | None = None
) -> PackedBatch:
    """Shift inside each sample, then concatenate and restart positions at zero."""
    lengths = torch.tensor([len(s) - 1 for s in samples], dtype=torch.long)
    return PackedBatch(
        torch.cat([s[:-1] for s in samples]),
        torch.cat([s[1:] for s in samples]),
        build_sequence_packing(lengths),
        tokens_by_source or {},
    )


@dataclass
class TrainingCollator:
    """Turn a list of source groups selected by DataLoader into one model input."""

    model: ModelConfig
    vocab_size: int
    seed: int

    @cached_property
    def noise_rng(self) -> torch.Generator:
        """Create the noise generator in the process that performs collation."""
        return torch.Generator().manual_seed(self.seed)

    def __call__(self, groups: list[SourceGroup]) -> ModelBatch:
        """Keep all sample boundaries and count targets before masking."""
        samples = []
        counts: Counter[str] = Counter()
        for source, group in groups:
            samples.extend(group)
            counts[source] += self.model.context_length
        batch = collate_packed_batch(samples, tokens_by_source=dict(counts))
        if isinstance(self.model, MixedBlockDiffusionConfig):
            return prepare_denoising_batch(
                self.model, batch, self.vocab_size, self.noise_rng, training=True
            )
        return batch
