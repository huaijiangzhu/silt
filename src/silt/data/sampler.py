"""Sample document indices by draw position and source token counts by batch index."""

from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import repeat

import numpy as np
import torch
from torch.utils.data import Sampler


def derive_source_seed(seed: int, source: str) -> int:
    """Keep a source's document order stable when other sources are added."""
    key = np.random.SeedSequence(seed, spawn_key=tuple(source.encode("utf-8")))
    return int(key.generate_state(1, dtype=np.uint64)[0])


@dataclass(frozen=True)
class BernoulliSelection:
    """Independently retain rows, drawing one by weight if none survived."""

    probabilities: np.ndarray = field(repr=False)

    def __call__(self, rng: np.random.Generator) -> np.ndarray:
        """Return indices relative to the original source."""
        p = self.probabilities
        selected = np.flatnonzero(rng.random(len(p)) < p)
        if not selected.size:
            selected = rng.choice(len(p), size=1, p=p / p.sum())
        return selected


def downsample_duplicates(
    texts: Sequence[str], exponent: float
) -> BernoulliSelection | None:
    """Compute retention probabilities once. Unique rows can use a plain shuffle."""
    counts = Counter(texts)
    if len(counts) == len(texts):
        return None
    probabilities = np.fromiter(
        (counts[text] ** -exponent for text in texts),
        dtype=np.float64,
        count=len(texts),
    )
    return BernoulliSelection(probabilities)


@dataclass(frozen=True)
class ShuffledSampler(Sampler[int]):
    """An infinite stream of row indices. Positions count retained documents."""

    size: int
    seed: int
    select_indices: Callable[[np.random.Generator], np.ndarray] | None = None

    def __post_init__(self) -> None:
        """An infinite stream needs at least one row."""
        if self.size <= 0:
            raise ValueError("Cannot sample an empty source")

    def __iter__(self) -> Iterator[int]:
        """Start an independent stream at the first draw."""
        return self.iter_from(0)

    def iter_from(self, start: int) -> Iterator[int]:
        """Seed each permutation by its first draw. Skip whole permutations when possible."""
        if start < 0:
            raise ValueError("start must be nonnegative")
        if self.size == 1 and self.select_indices is None:
            yield from repeat(0)
            return
        # Filtered permutations have variable lengths. On seek, reconstruct
        # their lengths without shuffling, reading text or tokenizing.
        first = start - start % self.size if self.select_indices is None else 0
        while True:
            rng = np.random.default_rng(
                np.random.SeedSequence(self.seed, spawn_key=(first,))
            )
            if self.select_indices is None:
                indices = rng.permutation(self.size)
            else:
                selected = self.select_indices(rng)
                if not len(selected):
                    raise ValueError("Expected a nonempty selection")
                if first + len(selected) <= start:
                    first += len(selected)
                    continue
                indices = rng.permutation(selected)
            offset = max(0, start - first)
            yield from map(int, indices[offset:])
            first += len(indices)

    def sample(self, start: int, count: int) -> torch.Tensor:
        """Read exactly count consecutive row indices without advancing any iterator."""
        if start < 0 or count < 0:
            raise ValueError("start and count must be nonnegative")
        indices = np.fromiter(self.iter_from(start), dtype=np.int64, count=count)
        return torch.from_numpy(indices)


class TokenBudgetSampler:
    """Allocate one batch of targets across sources with a multinomial draw."""

    def __init__(
        self, token_mixture: Mapping[str, float], *, tokens_per_batch: int, seed: int
    ) -> None:
        """Normalize relative weights in a stable source order."""
        self.sources = tuple(sorted(token_mixture))
        weights = np.array(
            [token_mixture[name] for name in self.sources], dtype=np.float64
        )
        if not self.sources or not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Source weights must be positive and finite")
        if tokens_per_batch <= 0:
            raise ValueError("tokens_per_batch must be positive")
        weights /= weights.max()
        self.probabilities = weights / weights.sum()
        self.tokens_per_batch = tokens_per_batch
        self.seed = seed

    def sample(self, batch_index: int) -> dict[str, int]:
        """Reproduce any zero-based batch budget without drawing earlier batches."""
        if batch_index < 0:
            raise ValueError("batch_index must be nonnegative")
        rng = np.random.default_rng([self.seed, batch_index])
        counts = rng.multinomial(n=self.tokens_per_batch, pvals=self.probabilities)
        return dict(zip(self.sources, counts.tolist(), strict=True))
