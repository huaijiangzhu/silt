"""Pack shifted pairs and record the boundaries between independent samples."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Self

import torch


@dataclass(frozen=True)
class PackedBatch:
    """Each sample spans sample_offsets[i] through sample_offsets[i + 1] exclusive."""

    input_ids: torch.Tensor
    target_ids: torch.Tensor
    sample_offsets: torch.Tensor
    tokens_by_source: dict[str, int] = field(default_factory=dict)

    @property
    def num_targets(self) -> int:
        """Count original next-token targets, including EOS."""
        return self.target_ids.numel()

    def to(self, device: str | torch.device, *, non_blocking: bool = False) -> Self:
        """Transfer the token pairs and sample boundaries together."""
        return type(self)(
            self.input_ids.to(device, non_blocking=non_blocking),
            self.target_ids.to(device, non_blocking=non_blocking),
            self.sample_offsets.to(device, non_blocking=non_blocking),
            self.tokens_by_source,
        )


def build_next_token_batch(
    samples_by_source: Mapping[str, Sequence[Sequence[int]]],
) -> PackedBatch:
    """Pair each input token with the next token in the same sample.

    [BOS, a, b, EOS] gives inputs [BOS, a, b] and targets [a, b, EOS].
    The batch records how many targets each source contributed, including EOS.
    """
    inputs = []
    targets = []
    offsets = [0]
    tokens_by_source = {}
    for source, samples in samples_by_source.items():
        start = len(targets)
        for sample in samples:
            inputs.extend(sample[:-1])
            targets.extend(sample[1:])
            offsets.append(len(targets))
        if len(targets) > start:
            tokens_by_source[source] = len(targets) - start

    return PackedBatch(
        input_ids=torch.tensor(inputs, dtype=torch.long),
        target_ids=torch.tensor(targets, dtype=torch.long),
        sample_offsets=torch.tensor(offsets, dtype=torch.long),
        tokens_by_source=tokens_by_source,
    )
