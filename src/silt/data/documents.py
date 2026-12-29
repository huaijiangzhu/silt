"""Read documents and their original split labels from a single Lance snapshot."""

from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

import lance
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds


class SourceSplit(StrEnum):
    """Labels supplied by a dataset publisher. Null means no published split."""

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


def load_documents(
    path: str | Path, *, source: str | Sequence[str], version: int | None = None
) -> tuple[pa.Table, int]:
    """Read selected rows in snapshot order without assigning experiment roles."""
    sources = [source] if isinstance(source, str) else list(source)
    if not sources or "all" in sources and sources != ["all"]:
        raise ValueError("Specify one or more sources or use 'all' alone")

    dataset = lance.dataset(str(path), version=version)
    predicate = None if sources == ["all"] else ds.field("source").isin(sources)
    columns = ["source", "text"]
    if "source_split" in dataset.schema.names:
        columns.append("source_split")
    rows = dataset.to_table(columns=columns, filter=predicate)
    if predicate is not None:
        missing = set(sources) - set(rows["source"].unique().to_pylist())
        if missing:
            raise ValueError(f"Unknown source: {sorted(missing)}")

    if "source_split" not in columns:
        rows = rows.append_column("source_split", pa.nulls(len(rows), pa.string()))
    if rows["source"].null_count:
        raise ValueError("Missing document source")
    for label in rows["source_split"].unique().to_pylist():
        if label is not None:
            SourceSplit(label)
    if (
        rows["text"].null_count
        or pc.any(pc.equal(pc.utf8_trim_whitespace(rows["text"]), "")).as_py()
    ):
        raise ValueError("Documents must have nonempty text")
    return rows, dataset.version
