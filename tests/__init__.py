"""Tests for Silt."""

import unittest
from pathlib import Path

import torch

TINY_CONFIG_PATH = Path(__file__).parent / "fixtures" / "tiny.json"

requires_cuda = unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    "Packed attention requires a CUDA GPU with BF16 support",
)
