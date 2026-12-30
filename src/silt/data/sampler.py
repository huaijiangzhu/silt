"""Sample snapshot rows by draw position and source token counts by batch index."""

from collections.abc import Iterator, Mapping
from itertools import repeat

import numpy as np


def derive_source_seed(seed: int, source: str) -> int:
    """Keep a source's document order stable when other sources are added."""
    key = np.random.SeedSequence(seed, spawn_key=tuple(source.encode("utf-8")))
    return int(key.generate_state(1, dtype=np.uint64)[0])


def shuffle_rows(rows: np.ndarray, *, seed: int, start: int = 0) -> Iterator[int]:
    """Yield snapshot row positions in repeatable random order, starting at a draw."""
    if start < 0 or not len(rows):
        raise ValueError("Expected a nonnegative draw and a nonempty source")
    if len(rows) == 1:
        yield from repeat(int(rows[0]))
        return

    offset = start % len(rows)
    first_draw = start - offset
    while True:
        rng = np.random.default_rng(
            np.random.SeedSequence(seed, spawn_key=(first_draw,))
        )
        yield from map(int, rng.permutation(rows)[offset:])
        first_draw += len(rows)
        offset = 0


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
