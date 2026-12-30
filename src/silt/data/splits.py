"""Resolve train and validation row indices for tokenizer or model training."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch

from silt.config import PredefinedSplitConfig, RandomSplitConfig, SplitConfig
from silt.data.documents import (
    DOCUMENT_SCAN_BATCH_SIZE,
    SourceSplit,
    read_texts,
    select_document_rows,
)


@dataclass(frozen=True)
class DocumentSplits:
    """Logical row indices per source in snapshot order, including repeats."""

    training: dict[str, np.ndarray]
    validation: dict[str, np.ndarray]


def _scan_texts(
    snapshot: lance.LanceDataset, rows: pa.Table
) -> Iterator[tuple[pa.Array, pa.ChunkedArray]]:
    """Read selected texts with their labels in bounded chunks for exact matching."""
    for batch in rows.to_batches(max_chunksize=DOCUMENT_SCAN_BATCH_SIZE):
        texts = read_texts(snapshot, batch.column("row_index").to_pylist())
        if (
            texts.null_count
            or pc.any(pc.equal(pc.utf8_trim_whitespace(texts), "")).as_py()
        ):
            raise ValueError("Documents must have nonempty text")
        yield batch.column("source_split"), texts


def _sample_validation_texts(
    snapshot: lance.LanceDataset,
    candidates: pa.Table,
    reserved: pa.ChunkedArray,
    config: RandomSplitConfig,
) -> pa.Array:
    """Draw from sorted distinct eligible texts with a dedicated seed."""
    unique = []
    for _, texts in _scan_texts(snapshot, candidates):
        eligible = pc.invert(pc.is_in(texts, value_set=reserved))
        unique.append(texts.filter(eligible).unique())
    groups = pa.chunked_array(unique, type=reserved.type).unique()
    if len(groups) < 2:
        return pa.array([], type=reserved.type)
    count = max(1, int(len(groups) * config.validation_fraction))
    rng = torch.Generator().manual_seed(config.seed)
    draws = torch.randperm(len(groups), generator=rng)[:count].numpy()
    return groups.take(pc.array_sort_indices(groups).take(draws))


def _group_by_source(rows: pa.Table) -> dict[str, np.ndarray]:
    """Retain only the row numbers needed for online reads."""
    return {
        name: rows["row_index"].filter(pc.equal(rows["source"], name)).to_numpy()
        for name in rows["source"].unique().to_pylist()
    }


def load_document_splits(
    snapshot: lance.LanceDataset, *, source: str | Sequence[str], config: SplitConfig
) -> DocumentSplits:
    """Protect test and validation texts across sources before drawing any holdout."""
    rows = select_document_rows(snapshot, source)
    labels = rows["source_split"]
    indices = rows["row_index"]
    test = read_texts(
        snapshot, indices.filter(pc.equal(labels, SourceSplit.TEST)).to_pylist()
    )
    published = read_texts(
        snapshot, indices.filter(pc.equal(labels, SourceSplit.VALIDATION)).to_pylist()
    )
    reserved = pa.chunked_array(test.chunks + published.chunks, type=test.type)

    if isinstance(config, PredefinedSplitConfig):
        if labels.null_count and config.unassigned is None:
            raise ValueError("Predefined split requires source_split on every row")
        candidates = rows.filter(labels.is_null())
        random_split = config.unassigned
    else:
        candidates = rows
        random_split = config

    sampled = pa.array([], type=test.type)
    if random_split is not None and len(candidates):
        sampled = _sample_validation_texts(snapshot, candidates, reserved, random_split)

    training_masks = []
    validation_masks = []
    for labels, texts in _scan_texts(snapshot, rows):
        matches = pc.is_in(texts, value_set=sampled)
        training = pc.invert(pc.or_(pc.is_in(texts, value_set=reserved), matches))
        if isinstance(config, PredefinedSplitConfig):
            # Test copies take priority. Only unlabeled rows can join the random holdout.
            validation_label = pc.fill_null(
                pc.equal(labels, SourceSplit.VALIDATION), False
            )
            validation = pc.or_(
                pc.and_(validation_label, pc.invert(pc.is_in(texts, value_set=test))),
                pc.and_(labels.is_null(), matches),
            )
        else:
            validation = matches
        training_masks.extend(training.chunks)
        validation_masks.extend(validation.chunks)

    train_rows = rows.filter(pa.chunked_array(training_masks, type=pa.bool_()))
    val_rows = rows.filter(pa.chunked_array(validation_masks, type=pa.bool_()))
    if not len(train_rows) or not len(val_rows):
        raise ValueError("Need nonempty training and validation splits")
    return DocumentSplits(
        training=_group_by_source(train_rows),
        validation=_group_by_source(val_rows),
    )
