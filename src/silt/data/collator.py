"""Assemble model inputs from a batch of selected samples."""

from collections import Counter
from dataclasses import dataclass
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


@dataclass(frozen=True)
class BatchCollator:
    """Shift packed samples and optionally denoise with fixed or sampled widths."""

    mask_id: int
    block_sizes: int | tuple[int, ...] | None

    def __call__(self, groups: list[SourceGroup], rng: torch.Generator) -> ModelBatch:
        """Count actual targets before masking, including partial groups."""
        samples = []
        counts: Counter[str] = Counter()
        for source, group in groups:
            samples.extend(group)
            counts[source] += sum(len(sample) - 1 for sample in group)
        batch = collate_packed_batch(samples, tokens_by_source=dict(counts))
        if self.block_sizes is None:
            return batch
        return prepare_denoising_batch(
            batch, self.mask_id, rng, block_sizes=self.block_sizes
        )

    def by_source(
        self, groups: list[SourceGroup], rng: torch.Generator
    ) -> list[tuple[str, ModelBatch]]:
        """Keep adjacent sources separate when a loader batch spans a boundary."""
        return [
            (name, self(list(run), rng))
            for name, run in groupby(groups, key=itemgetter(0))
        ]
