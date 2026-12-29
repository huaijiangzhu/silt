"""Assemble model inputs from a batch of selected samples."""

from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from itertools import groupby
from operator import itemgetter

import torch

from silt.data.diffusion import DenoisingBatch, prepare_denoising_batch
from silt.data.packing import PackedBatch, SourceGroup, build_sequence_packing

type ModelBatch = PackedBatch | DenoisingBatch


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


def collate_groups(groups: list[SourceGroup]) -> PackedBatch:
    """Shift all samples, counting actual targets including partial groups."""
    samples = []
    counts: Counter[str] = Counter()
    for source, group in groups:
        samples.extend(group)
        counts[source] += sum(len(sample) - 1 for sample in group)
    return collate_packed_batch(samples, tokens_by_source=dict(counts))


def collate_by_source(groups: list[SourceGroup]) -> list[tuple[str, PackedBatch]]:
    """Return clean next-token batches, keeping adjacent sources separate."""
    return [
        (name, collate_groups(list(run)))
        for name, run in groupby(groups, key=itemgetter(0))
    ]


@dataclass(frozen=True)
class DenoisingCollator:
    """Add sampled block widths and noise to the shifted targets."""

    mask_id: int
    block_sizes: tuple[int, ...]
    seed: int

    @cached_property
    def noise_rng(self) -> torch.Generator:
        """Initialize the noise stream inside the worker on first use."""
        return torch.Generator().manual_seed(self.seed)

    def __call__(self, groups: list[SourceGroup]) -> DenoisingBatch:
        """Select noisy targets only after counting every original target."""
        return prepare_denoising_batch(
            collate_groups(groups),
            self.mask_id,
            self.noise_rng,
            block_sizes=self.block_sizes,
        )
