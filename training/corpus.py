"""Read a Lance snapshot and split whole documents before tokenization."""

from collections.abc import Sequence
from pathlib import Path

import lance
import torch


def load_documents(
    path: str | Path, *, source: str, version: int | None = None
) -> tuple[list[str], int]:
    """Return documents from the requested source and the resolved snapshot version."""
    dataset = lance.dataset(str(path), version=version)
    documents = []
    for batch in dataset.to_batches(columns=["source", "text"]):
        documents.extend(
            row["text"] for row in batch.to_pylist() if row["source"] == source
        )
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
