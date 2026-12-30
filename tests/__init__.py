"""Tests for Silt."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import lance
import numpy as np
import pyarrow as pa
import torch

from silt.config import TokenizerTrainingConfig, TrainingConfig
from silt.data import PackedBatch, build_next_token_batch
from silt.data.dataloader import DataLoader
from silt.data.splits import DocumentSplits
from silt.tokenizers import Tokenizer
from silt.train_tokenizer import train_tokenizer

TINY_CONFIG_PATH = Path(__file__).parent / "fixtures" / "tiny.json"

requires_cuda = unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    "Packed attention requires a CUDA GPU with BF16 support",
)

TOKENIZER_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/tokenizer.json"


def train_test_tokenizer(path: Path) -> str:
    """Prepare a standalone tokenizer for a synthetic training run."""
    out = path.parent / "tokenizer"
    train_tokenizer(
        path,
        source=["all"],
        version=None,
        config=TokenizerTrainingConfig.model_validate_json(
            TOKENIZER_CONFIG_PATH.read_bytes()
        ),
        out=out,
    )
    return str(out)


def make_test_batch(samples: list[torch.Tensor] | list[list[int]]) -> PackedBatch:
    """Build a next-token batch for synthetic samples from a single source."""
    return build_next_token_batch(
        {"test": [s.tolist() if isinstance(s, torch.Tensor) else s for s in samples]}
    )


def make_test_loader(
    test: unittest.TestCase,
    tokenizer: Tokenizer,
    config: TrainingConfig,
    *,
    training: dict[str, list[str]] | None = None,
    validation: dict[str, list[str]] | None = None,
) -> DataLoader:
    """Build a real snapshot with known row positions for packing and prefetch tests."""
    root = Path(test.enterContext(TemporaryDirectory()))
    texts = []

    def append_rows(sources: dict[str, list[str]]) -> dict[str, np.ndarray]:
        """Record each source's offsets before appending the next one."""
        rows = {}
        for name, documents in sources.items():
            start = len(texts)
            texts.extend(documents)
            rows[name] = np.arange(start, len(texts))
        return rows

    splits = DocumentSplits(append_rows(training or {}), append_rows(validation or {}))
    snapshot = lance.write_dataset(pa.table({"text": texts}), str(root / "test.lance"))
    return test.enterContext(DataLoader(snapshot, tokenizer, splits, config))
