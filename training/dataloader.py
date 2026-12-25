"""Batch independent sequences by target count, without padding."""

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset, Sampler


@dataclass(frozen=True)
class SequencePacking:
    """Positions and boundaries for a flat stream of independent sequences."""

    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int


@dataclass(frozen=True)
class PackedBatch:
    """Pair model inputs with next-token targets for the training loop."""

    input_ids: torch.Tensor
    target_ids: torch.Tensor
    packing: SequencePacking

    def to(self, device: str) -> "PackedBatch":
        """Move the tensors together, retaining the host-side maximum."""
        return PackedBatch(
            self.input_ids.to(device),
            self.target_ids.to(device),
            SequencePacking(
                self.packing.position_ids.to(device),
                self.packing.cu_seqlens.to(device),
                self.packing.max_seqlen,
            ),
        )

    def prefix(self, tokens: int) -> "PackedBatch":
        """Trim the final CPU batch to the exact remaining training budget."""
        if tokens < 1:
            raise ValueError("Expected a positive token budget")
        if tokens >= self.input_ids.numel():
            return self
        boundaries = self.packing.cu_seqlens
        ends = boundaries[boundaries < tokens]
        offsets = torch.cat([ends, ends.new_tensor([tokens])])
        return PackedBatch(
            self.input_ids[:tokens],
            self.target_ids[:tokens],
            SequencePacking(
                self.packing.position_ids[:tokens], offsets, int(offsets.diff().max())
            ),
        )


class TokenBatchSampler(Sampler[list[int]]):
    """Pack shuffled whole samples greedily under a target-token cap."""

    def __init__(
        self,
        dataset: Dataset[torch.Tensor],
        tokens_per_batch: int,
        rng: torch.Generator | None = None,
    ) -> None:
        """Cache prediction lengths, excluding each sample's extra input token."""
        self.lengths = [len(sample) - 1 for sample in dataset]
        if tokens_per_batch < 1 or any(
            not 1 <= n <= tokens_per_batch for n in self.lengths
        ):
            raise ValueError("Each sample must fit the positive batch budget")
        self.tokens_per_batch = tokens_per_batch
        self.rng = rng

    def __iter__(self) -> Iterator[list[int]]:
        """Keep validation order fixed and emit the partial tail once."""
        size = len(self.lengths)
        indices = (
            range(size)
            if self.rng is None
            else torch.randperm(size, generator=self.rng).tolist()
        )
        batch = []
        count = 0
        for index in indices:
            length = self.lengths[index]
            if count + length > self.tokens_per_batch:
                yield batch
                batch = []
                count = 0
            batch.append(index)
            count += length
        if batch:
            yield batch


def collate_packed_batch(samples: list[torch.Tensor]) -> PackedBatch:
    """Shift inside each sample, then concatenate and restart positions at zero."""
    lengths = torch.tensor([len(s) - 1 for s in samples], dtype=torch.int32)
    offsets = torch.zeros(len(samples) + 1, dtype=torch.int32)
    torch.cumsum(lengths, dim=0, out=offsets[1:])
    positions = torch.arange(int(offsets[-1])) - offsets[:-1].repeat_interleave(lengths)
    return PackedBatch(
        torch.cat([s[:-1] for s in samples]),
        torch.cat([s[1:] for s in samples]),
        SequencePacking(positions, offsets, int(lengths.max())),
    )


def create_dataloader(
    dataset: Dataset[torch.Tensor],
    tokens_per_batch: int,
    *,
    shuffle_rng: torch.Generator | None = None,
) -> DataLoader[PackedBatch]:
    """Use separate generators for sample order and DataLoader worker seeds."""
    return DataLoader(
        dataset,
        batch_sampler=TokenBatchSampler(dataset, tokens_per_batch, shuffle_rng),
        collate_fn=collate_packed_batch,
        generator=torch.Generator(),
    )
