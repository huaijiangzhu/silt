"""Tests for Silt."""

import unittest
from pathlib import Path

import torch

from silt.config import TokenizerTrainingConfig
from silt.data import PackedBatch, build_next_token_batch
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
