"""Address document and source draws by position, independently of read sizes."""

from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import count, repeat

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


class WeightedSampler(Sampler[int]):
    """Draw with replacement. An optional limit bounds each pass over the sampler."""

    def __init__(
        self, weights: Sequence[float], *, seed: int, num_samples: int | None = None
    ) -> None:
        """Prepare the cumulative distribution once for this stream."""
        values = np.asarray(weights, dtype=np.float64)
        if not len(values) or not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Weights must be positive and finite")
        if num_samples is not None and num_samples < 0:
            raise ValueError("num_samples must be nonnegative")
        self.num_samples = num_samples
        self.seed = seed
        cumulative = (values / values.max()).cumsum()
        self.cdf = cumulative / cumulative[-1]

    def sample(self, start: int, count: int) -> torch.Tensor:
        """Use one float64 uniform per PCG64 step, so splitting reads never changes draws."""
        if start < 0 or count < 0:
            raise ValueError("start and count must be nonnegative")
        rng = np.random.Generator(np.random.PCG64(self.seed).advance(start))
        uniforms = rng.random(count)
        return torch.from_numpy(self.cdf.searchsorted(uniforms, side="right"))

    def __iter__(self) -> Iterator[int]:
        """Amortize lookups without materializing the full run's source order."""
        buffer_size = 1024
        for start in count(step=buffer_size):
            size = buffer_size
            if self.num_samples is not None:
                if start >= self.num_samples:
                    return
                size = min(size, self.num_samples - start)
            yield from self.sample(start, size).tolist()
