"""Resolve one experiment's train and validation sets for tokenizer or model training."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import torch

from silt.config import PredefinedSplitConfig, RandomSplitConfig, SplitConfig
from silt.data.documents import SourceSplit, load_documents


@dataclass(frozen=True)
class DocumentSplits:
    """Keep each source's documents in snapshot order, including repeated rows."""

    training: dict[str, list[str]]
    validation: dict[str, list[str]]


def load_document_splits(
    path: str | Path,
    *,
    source: str | Sequence[str],
    version: int | None,
    config: SplitConfig,
) -> tuple[DocumentSplits, int]:
    """Apply the same snapshot selection and holdout rules for both trainers."""
    rows, version = load_documents(path, source=source, version=version)
    return split_documents(rows, config), version


def _sample_validation_texts(
    texts: pa.ChunkedArray, config: RandomSplitConfig
) -> pa.Array:
    """Sample distinct texts in a deterministic order with a dedicated seed."""
    groups = sorted(texts.unique().to_pylist())
    if len(groups) < 2:
        return pa.array([], type=texts.type)
    count = max(1, int(len(groups) * config.validation_fraction))
    rng = torch.Generator().manual_seed(config.seed)
    indices = torch.randperm(len(groups), generator=rng)[:count].tolist()
    return pa.array([groups[i] for i in indices], type=texts.type)


def _group_by_source(rows: pa.Table) -> dict[str, list[str]]:
    """Materialize text only for documents used by the experiment."""
    result: dict[str, list[str]] = defaultdict(list)
    for batch in rows.to_batches():
        for source, text in zip(
            batch.column("source").to_pylist(), batch.column("text").to_pylist()
        ):
            result[source].append(text)
    return dict(result)


def split_documents(rows: pa.Table, config: SplitConfig) -> DocumentSplits:
    """Protect test and validation texts across sources before drawing any holdout."""
    labels = rows["source_split"]
    texts = rows["text"]
    # A training row can repeat a published holdout verbatim, even across sources.
    test = pc.fill_null(pc.equal(labels, SourceSplit.TEST), False)
    validation = pc.fill_null(pc.equal(labels, SourceSplit.VALIDATION), False)
    reserved = texts.filter(pc.or_(test, validation))
    training = pc.invert(pc.is_in(texts, value_set=reserved))

    if isinstance(config, PredefinedSplitConfig):
        if labels.null_count and config.unassigned is None:
            raise ValueError("Predefined split requires source_split on every row")
        test_copies = pc.is_in(texts, value_set=texts.filter(test))
        validation = pc.and_(validation, pc.invert(test_copies))
        candidates = pc.and_(training, labels.is_null())
        random_split = config.unassigned
    else:
        # Draw a fresh holdout from eligible rows. Published holdouts stay unused.
        validation = pa.repeat(False, len(rows))
        candidates = training
        random_split = config

    if random_split is not None and pc.any(candidates).as_py():
        sampled = _sample_validation_texts(texts.filter(candidates), random_split)
        matches = pc.is_in(texts, value_set=sampled)
        training = pc.and_(training, pc.invert(matches))
        validation = pc.or_(validation, pc.and_(candidates, matches))

    if not pc.any(training).as_py() or not pc.any(validation).as_py():
        raise ValueError("Need nonempty training and validation splits")
    return DocumentSplits(
        training=_group_by_source(rows.filter(training)),
        validation=_group_by_source(rows.filter(validation)),
    )
