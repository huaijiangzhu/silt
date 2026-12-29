"""Sample documents within each source and interleave the resulting streams."""

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import islice

import torch

from silt.data.dataset import DocumentDataset
from silt.data.packing import SourceGroup

type Packer = Callable[[Iterable[torch.Tensor]], Iterator[list[torch.Tensor]]]


def keep_probabilities(texts: Sequence[str], frequency_exponent: float) -> torch.Tensor:
    """Discount exact duplicates within one source."""
    counts = Counter(texts)
    return torch.tensor(
        [counts[text] ** (-frequency_exponent) for text in texts], dtype=torch.float64
    )


def sample_documents(
    documents: DocumentDataset,
    *,
    probabilities: torch.Tensor,
    rng: torch.Generator,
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
        raise ValueError("Need at least one source")
    names = sorted(datasets)
    relative = torch.tensor(
        [weights.get(name, 1.0) for name in names], dtype=torch.float64
    )
    if not torch.isfinite(relative).all() or (relative <= 0).any():
        raise ValueError("Source weights must be positive and finite")
    # Batch the source draws without reading ahead from any stream.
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
                raise ValueError(f"Source {name!r} was exhausted") from exc
            yield name, item


def sample_mixture(
    sources: Mapping[str, DocumentDataset],
    *,
    pack: Packer,
    weights: Mapping[str, float],
    frequency_exponent: float,
    source_selection_seed: int,
    document_order_seed: int,
    num_groups: int,
) -> Iterator[SourceGroup]:
    """Mix independently shuffled sources until the requested group count."""
    streams = {}
    # Allocate consecutive document seeds in stable source order.
    for seed, name in enumerate(sorted(sources), start=document_order_seed):
        documents = sources[name]
        draws = sample_documents(
            documents,
            probabilities=keep_probabilities(documents.texts, frequency_exponent),
            rng=torch.Generator().manual_seed(seed),
        )
        streams[name] = pack(draws)
    mixture = mix_datasets(
        streams,
        weights=weights,
        rng=torch.Generator().manual_seed(source_selection_seed),
    )
    yield from islice(mixture, num_groups)


def read_sources_in_order(
    sources: Mapping[str, DocumentDataset], *, pack: Packer
) -> Iterator[SourceGroup]:
    """Read each document once and flush the last group of every source."""
    for source, documents in sources.items():
        for group in pack(documents):
            yield source, group
