"""Draw documents within a source and mix equal-length sequences across sources."""

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence

import torch

from silt.data.dataset import DocumentDataset


def keep_probabilities(texts: Sequence[str], frequency_exponent: float) -> torch.Tensor:
    """Discount exact duplicates within one training source."""
    counts = Counter(texts)
    return torch.tensor(
        [counts[text] ** (-frequency_exponent) for text in texts], dtype=torch.float64
    )


def sample_documents(
    documents: DocumentDataset, *, probabilities: torch.Tensor, rng: torch.Generator
) -> Iterator[torch.Tensor]:
    """Repeat independently shuffled passes over the retained whole documents."""
    if not len(documents) or probabilities.shape != (len(documents),):
        raise ValueError(
            "Expected one keep probability per document in a nonempty source"
        )
    while True:
        selected = torch.bernoulli(probabilities, generator=rng).nonzero().flatten()
        if not selected.numel():
            # Ensure a tiny source makes progress even if every draw was rejected.
            selected = torch.multinomial(probabilities, 1, generator=rng)
        order = torch.randperm(len(selected), generator=rng)
        for index in selected[order].tolist():
            yield documents[index]


def mix_datasets[T](
    datasets: Mapping[str, Iterator[T]],
    *,
    weights: Mapping[str, float],
    rng: torch.Generator,
) -> Iterator[tuple[str, T]]:
    """Draw a source by relative weight and advance only its stream."""
    if not datasets:
        raise ValueError("Need at least one training source")
    names = sorted(datasets)
    relative = torch.tensor(
        [weights.get(name, 1.0) for name in names], dtype=torch.float64
    )
    if not torch.isfinite(relative).all() or (relative <= 0).any():
        raise ValueError("Source weights must be positive and finite")
    # Batch the source draws without pulling any sequences ahead of time.
    draws_per_call = 1024
    while True:
        choices = torch.multinomial(
            relative, draws_per_call, replacement=True, generator=rng
        )
        for index in choices.tolist():
            name = names[index]
            try:
                item = next(datasets[name])
            except StopIteration as exc:
                raise ValueError(f"Training source {name!r} was exhausted") from exc
            yield name, item
