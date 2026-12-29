"""Assemble model inputs from a batch of selected samples."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from itertools import groupby
from operator import itemgetter

import torch

from silt.data.diffusion import DenoisingBatch, prepare_denoising_batch
from silt.data.packing import PackedBatch, SourceGroup, build_sequence_packing

type ModelBatch = PackedBatch | DenoisingBatch


def build_next_token_batch(groups: Iterable[SourceGroup]) -> PackedBatch:
    """Pair each input token with the next token in the same sample.

    [BOS, a, b, EOS] gives inputs [BOS, a, b] and targets [a, b, EOS].
    Positions start at zero in each sample. Attention stays within the sample.
    The batch records how many targets each source contributed, including EOS.
    """
    inputs = []
    targets = []
    lengths = []
    tokens_by_source: Counter[str] = Counter()
    for source, samples in groups:
        for sample in samples:
            inputs.append(sample[:-1])
            targets.append(sample[1:])
            num_targets = len(sample) - 1
            lengths.append(num_targets)
            tokens_by_source[source] += num_targets

    return PackedBatch(
        input_ids=torch.cat(inputs),
        target_ids=torch.cat(targets),
        packing=build_sequence_packing(torch.tensor(lengths, dtype=torch.long)),
        tokens_by_source=dict(tokens_by_source),
    )


def build_next_token_batches_by_source(
    groups: list[SourceGroup],
) -> list[tuple[str, PackedBatch]]:
    """Build a separate next-token batch whenever the source changes."""
    return [
        (source, build_next_token_batch(source_groups))
        for source, source_groups in groupby(groups, key=itemgetter(0))
    ]


@dataclass(frozen=True)
class DenoisingCollator:
    """Sample a block width for each sample and mask targets in blocks wider than one."""

    mask_id: int
    block_sizes: tuple[int, ...]
    seed: int

    @cached_property
    def noise_rng(self) -> torch.Generator:
        """Initialize the noise stream inside the worker on first use."""
        return torch.Generator().manual_seed(self.seed)

    def __call__(self, groups: list[SourceGroup]) -> DenoisingBatch:
        """Keep the target counts from the next-token batch before masking."""
        return prepare_denoising_batch(
            build_next_token_batch(groups),
            self.mask_id,
            self.noise_rng,
            block_sizes=self.block_sizes,
        )
