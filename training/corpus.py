"""Read a Lance snapshot and split whole documents before tokenization."""

from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import lance
import pyarrow.dataset as ds
import torch


def load_documents(
    path: str | Path, *, source: str | Sequence[str], version: int | None = None
) -> tuple[list[str], int]:
    """Read selected texts in snapshot order, preserving duplicate documents."""
    rows, version = load_source_documents(path, source=source, version=version)
    return [text for _, text in rows], version


def load_source_documents(
    path: str | Path, *, source: str | Sequence[str], version: int | None = None
) -> tuple[list[tuple[str, str]], int]:
    """Keep source labels alongside texts for document sampling."""
    sources = [source] if isinstance(source, str) else list(source)
    if not sources or "all" in sources and sources != ["all"]:
        raise ValueError("Specify one or more sources or use 'all' alone")
    dataset = lance.dataset(str(path), version=version)
    predicate = None
    if sources != ["all"]:
        field = ds.field("source")
        for name in sources:
            if not dataset.count_rows(filter=field == name):
                raise ValueError(f"Unknown source: {name}")
        predicate = field.isin(sources)
    documents = []
    for batch in dataset.to_batches(columns=["source", "text"], filter=predicate):
        documents.extend(zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()))
    return documents, dataset.version


def split_documents(
    documents: Sequence[str], *, validation_fraction: float, rng: torch.Generator
) -> tuple[list[str], list[str]]:
    """Keep exact copies together and reserve at least one distinct document."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    groups = sorted(set(documents))
    if len(groups) < 2 or any(not document.strip() for document in groups):
        raise ValueError("Need at least two distinct, nonempty documents")
    validation_count = max(1, int(len(groups) * validation_fraction))
    order = torch.randperm(len(groups), generator=rng)
    held_out = {groups[i] for i in order[:validation_count].tolist()}
    train, val = [], []
    for document in documents:
        if document in held_out:
            val.append(document)
        else:
            train.append(document)
    return train, val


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
