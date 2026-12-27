"""Tests for Silt."""

import unittest

import torch

requires_cuda = unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    "Packed attention requires a CUDA GPU with BF16 support",
)
