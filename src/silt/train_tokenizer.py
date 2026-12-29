"""Train a reusable Unicode BPE tokenizer on a Lance snapshot."""

import argparse
import json
import os
from pathlib import Path

from silt.config import TokenizerTrainingConfig
from silt.data.splits import load_document_splits
from silt.tokenizers import fit_tokenizer, save_tokenizer


def train_tokenizer(
    data: str | Path,
    *,
    source: list[str],
    version: int | None,
    config: TokenizerTrainingConfig,
    out: Path,
) -> None:
    """Fit only training texts and record how to reproduce the vocabulary."""
    if out.exists():
        raise FileExistsError(out)
    splits, version = load_document_splits(
        data, source=source, version=version, config=config.split
    )
    tokenizer = fit_tokenizer(config.tokenizer, splits.training)
    counts = {name: len(group) for name, group in splits.training.items()}
    metadata = {
        "data": str(data),
        "version": version,
        "source": source,
        "training_documents": counts,
        "source_weights": {name: 1 / len(counts) for name in counts},
        "vocab_size": tokenizer.vocab_size,
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(config.model_dump_json(indent=2), encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    save_tokenizer(tokenizer, out / "tokenizer.json")
    print(
        f"Saved {tokenizer.vocab_size} tokens from {sum(counts.values())} documents to {out}"
    )


def main() -> None:
    """Read the tokenizer preset and select the input snapshot."""
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/documents.lance")
    parser.add_argument("--version", type=int)
    parser.add_argument(
        "--source",
        nargs="+",
        default=["all"],
        help="Give each selected source equal weight (default: all sources)",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/tokenizer.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train_tokenizer(
        args.data,
        source=args.source,
        version=args.version,
        config=TokenizerTrainingConfig.model_validate_json(args.config.read_bytes()),
        out=args.out,
    )


if __name__ == "__main__":
    main()
