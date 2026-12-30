"""Select logical row positions in one pinned Lance snapshot."""

from collections.abc import Sequence
from enum import StrEnum

import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

# Bound temporary Arrow and Python text buffers during split and vocabulary scans.
DOCUMENT_SCAN_BATCH_SIZE = 65_536


class SourceSplit(StrEnum):
    """Labels supplied by a dataset publisher. Null means no published split."""

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


def select_document_rows(
    snapshot: lance.LanceDataset, source: str | Sequence[str]
) -> pa.Table:
    """Number live rows before filtering so the indices work with snapshot.take."""
    sources = [source] if isinstance(source, str) else list(source)
    if not sources or "all" in sources and sources != ["all"]:
        raise ValueError("Specify one or more sources or use 'all' alone")

    rows = snapshot.to_table(columns=["source", "source_split"], scan_in_order=True)
    rows = rows.append_column(
        "row_index", pa.array(np.arange(len(rows), dtype=np.int64))
    )
    if sources != ["all"]:
        rows = rows.filter(pc.is_in(rows["source"], value_set=pa.array(sources)))
        missing = set(sources) - set(rows["source"].unique().to_pylist())
        if missing:
            raise ValueError(f"Unknown source: {sorted(missing)}")

    if rows["source"].null_count:
        raise ValueError("Missing document source")
    for label in rows["source_split"].unique().to_pylist():
        if label is not None:
            SourceSplit(label)
    return rows


def read_texts(snapshot: lance.LanceDataset, rows: Sequence[int]) -> pa.ChunkedArray:
    """Read just the requested documents, preserving row order and multiplicity."""
    return snapshot.take(rows, columns=["text"])["text"]
