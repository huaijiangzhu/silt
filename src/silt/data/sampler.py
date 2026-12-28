"""Select whole documents, then shuffle and batch their samples by target count."""

from collections import Counter
from collections.abc import Iterator, Sequence

import torch
from torch.utils.data import Dataset, Sampler, Subset


def keep_probabilities(
    rows: Sequence[tuple[str, str]],
    frequency_exponent: float,
    source_weights: dict[str, float],
) -> torch.Tensor:
    """Discount exact copies across all training sources, then scale each source."""
    counts = Counter(text for _, text in rows)
    return torch.tensor(
        [
            source_weights.get(source, 1.0) * counts[text] ** (-frequency_exponent)
            for source, text in rows
        ],
        dtype=torch.float64,
    )


def sample_documents(
    documents: Dataset[torch.Tensor],
    probabilities: torch.Tensor,
    rng: torch.Generator,
) -> Subset[torch.Tensor]:
    """Keep each document independently, drawing at least one per epoch."""
    if probabilities.shape != (len(documents),):
        raise ValueError("Expected one keep probability per document")
    selected = torch.bernoulli(probabilities, generator=rng).nonzero().flatten()
    if not selected.numel():
        selected = torch.multinomial(probabilities, 1, generator=rng)
    return Subset(documents, selected.tolist())


class TokenBatchSampler(Sampler[list[int]]):
    """Pack shuffled whole samples greedily under a target-token cap."""

    def __init__(
        self,
        samples: Sequence[torch.Tensor],
        tokens_per_batch: int,
        rng: torch.Generator | None = None,
    ) -> None:
        """Cache prediction lengths, excluding each sample's extra input token."""
        self.lengths = [len(sample) - 1 for sample in samples]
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
