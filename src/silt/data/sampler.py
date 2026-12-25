"""Sample batches by target count."""

from collections.abc import Iterator

import torch
from torch.utils.data import Dataset, Sampler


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
