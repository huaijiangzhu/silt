"""Choose document indices before tokenization."""

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
from torch.utils.data import Sampler


def keep_probabilities(texts: Sequence[str], frequency_exponent: float) -> torch.Tensor:
    """Discount exact duplicates within one source."""
    counts = Counter(texts)
    return torch.tensor(
        [counts[text] ** (-frequency_exponent) for text in texts], dtype=torch.float64
    )


@dataclass
class ShuffledDocumentSampler(Sampler[int]):
    """Repeat shuffled passes, downsampling duplicate texts independently each pass."""

    texts: Sequence[str]
    frequency_exponent: float
    seed: int

    def __post_init__(self) -> None:
        """An infinite sampler needs at least one document to draw."""
        if not self.texts:
            raise ValueError("Cannot sample an empty source")

    def __iter__(self) -> Iterator[int]:
        """Yield retained indices, drawing one fallback if an entire pass is rejected."""
        rng = torch.Generator().manual_seed(self.seed)
        probabilities = keep_probabilities(self.texts, self.frequency_exponent)
        while True:
            selected = torch.bernoulli(probabilities, generator=rng).nonzero().flatten()
            if not selected.numel():
                selected = torch.multinomial(probabilities, 1, generator=rng)
            order = torch.randperm(len(selected), generator=rng)
            yield from selected[order].tolist()
