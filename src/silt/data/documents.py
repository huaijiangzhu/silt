"""Read a Lance snapshot and split whole documents before tokenization."""

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import lance
import pyarrow.dataset as ds
import torch

from silt.config import TrainingConfig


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
    dataset = lance.dataset(str(path), version=version)
    sources = _select_sources(dataset, source)
    return list(_read_rows(dataset, sources)), dataset.version


def _select_sources(
    dataset: lance.LanceDataset,
    source: str | Sequence[str],
    *,
    reserved: frozenset[str] = frozenset(),
) -> set[str]:
    """Expand all on the pinned snapshot without loading document text."""
    sources = [source] if isinstance(source, str) else list(source)
    if not sources or "all" in sources and sources != ["all"]:
        raise ValueError("Specify one or more sources or use 'all' alone")
    if sources == ["all"]:
        return {
            name
            for batch in dataset.to_batches(columns=["source"])
            for name in batch.column(0).unique().to_pylist()
            if name not in reserved
        }
    if forbidden := reserved.intersection(sources):
        raise ValueError(f"Held-out sources cannot train: {sorted(forbidden)}")
    return set(sources)


def _read_rows(
    dataset: lance.LanceDataset, sources: set[str]
) -> Iterator[tuple[str, str]]:
    """Read just the requested sources, preserving the order of the snapshot."""
    if not sources:
        return
    predicate = ds.field("source").isin(sorted(sources))
    missing = sources.copy()
    for batch in dataset.to_batches(columns=["source", "text"], filter=predicate):
        missing.difference_update(batch.column(0).unique().to_pylist())
        yield from zip(batch.column(0).to_pylist(), batch.column(1).to_pylist())
    if missing:
        raise ValueError(f"Unknown source: {sorted(missing)}")


def _sample_validation_texts(
    groups: set[str], validation_fraction: float, rng: torch.Generator
) -> set[str]:
    """Draw from sorted unique texts so that a seed works across processes."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    if len(groups) < 2 or any(not document.strip() for document in groups):
        raise ValueError("Need at least two distinct, nonempty documents")
    texts = sorted(groups)
    validation_count = max(1, int(len(texts) * validation_fraction))
    order = torch.randperm(len(texts), generator=rng)
    return {texts[i] for i in order[:validation_count].tolist()}


def split_documents(
    documents: Sequence[str], *, validation_fraction: float, rng: torch.Generator
) -> tuple[list[str], list[str]]:
    """Keep exact copies together and reserve at least one distinct document."""
    held_out = _sample_validation_texts(set(documents), validation_fraction, rng)
    train, val = [], []
    for document in documents:
        if document in held_out:
            val.append(document)
        else:
            train.append(document)
    return train, val


@dataclass(frozen=True)
class DocumentSplits:
    """Group texts by training source after resolving cross-split duplicates."""

    training: dict[str, list[str]]
    validation: dict[str, list[str]]
    version: int


def load_document_splits(
    path: str | Path,
    *,
    source: str | Sequence[str],
    version: int | None,
    config: TrainingConfig,
) -> DocumentSplits:
    """Reserve test and validation texts before sampling or fitting the tokenizer."""
    dataset = lance.dataset(str(path), version=version)
    reserved = frozenset(
        name
        for split in config.predefined_splits.values()
        for name in (split.validation, split.test)
    )
    sources = _select_sources(dataset, source, reserved=reserved)

    predefined = {
        name: split
        for name, split in config.predefined_splits.items()
        if name in sources
    }
    validation_names = {split.validation: name for name, split in predefined.items()}
    test_names = {split.test for split in predefined.values()}
    test_texts = {text for _, text in _read_rows(dataset, test_names)}
    validation: dict[str, list[str]] = defaultdict(list)
    for name, text in _read_rows(dataset, set(validation_names)):
        if not text.strip():
            raise ValueError(f"Empty validation document in {name}")
        if text not in test_texts:
            validation[validation_names[name]].append(text)
    if missing := predefined.keys() - validation.keys():
        raise ValueError(f"No validation documents left for {sorted(missing)}")

    # Only unsplit sources need a randomized holdout. Exact copies stay together
    # even when an ordinary source and a predefined source share a document.
    held_out = {text for texts in validation.values() for text in texts}
    ordinary = sources - predefined.keys()
    training: dict[str, list[str]] = defaultdict(list)
    if ordinary:
        rows = [
            (name, text)
            for name, text in _read_rows(dataset, ordinary)
            if text not in test_texts
        ]
        candidates = {text for _, text in rows} - held_out
        if not predefined or len(candidates) >= 2:
            rng = torch.Generator().manual_seed(config.seed)
            held_out.update(
                _sample_validation_texts(candidates, config.validation_fraction, rng)
            )
        for name, text in rows:
            group = validation if text in held_out else training
            group[name].append(text)

    for name, text in _read_rows(dataset, set(predefined)):
        if not text.strip():
            raise ValueError(f"Empty training document in {name}")
        if text not in test_texts and text not in held_out:
            training[name].append(text)
    if not training or predefined.keys() - training.keys():
        raise ValueError("No training documents left after excluding held-out texts")
    return DocumentSplits(dict(training), dict(validation), dataset.version)
