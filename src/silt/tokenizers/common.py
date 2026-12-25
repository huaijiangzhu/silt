"""Shared Unicode segmentation and reserved token IDs."""

import json
from abc import ABC, abstractmethod
from collections.abc import Iterable
from enum import IntEnum
from pathlib import Path

import regex

# Keep skin tones, variation selectors and joined emoji with their base.
GRAPHEME = regex.compile(r"\X")


class SpecialToken(IntEnum):
    """Stable IDs reserved in every checkpoint."""

    PAD = 0
    BOS = 1
    EOS = 2
    UNK = 3


class Tokenizer(ABC):
    """Encode documents and save fitted state without model or run metadata."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Return the number of token IDs."""

    @abstractmethod
    def encode(self, document: str) -> list[int]:
        """Encode a document with its boundary markers."""

    @abstractmethod
    def decode(self, ids: Iterable[int]) -> str:
        """Decode token IDs up to the first end marker."""

    @abstractmethod
    def state_dict(self) -> dict:
        """Return the JSON-compatible fitted state."""

    def save(self, path: Path) -> None:
        """Write an independent UTF-8 tokenizer file."""
        path.write_text(
            json.dumps(self.state_dict(), ensure_ascii=False), encoding="utf-8"
        )
