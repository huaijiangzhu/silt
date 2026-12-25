"""Character IDs shared by training and generation."""

from collections.abc import Iterable, Sequence
from enum import IntEnum
from typing import Self

import regex

# Keep skin tones, variation selectors and joined emoji with their base.
GRAPHEME = regex.compile(r"\X")


class SpecialToken(IntEnum):
    """Stable IDs reserved in every checkpoint."""

    PAD = 0
    BOS = 1
    EOS = 2
    UNK = 3


class CharacterTokenizer:
    """Map Unicode grapheme clusters to IDs after the reserved special tokens."""

    def __init__(self, chars: Sequence[str]) -> None:
        """Restore the exact alphabet order stored in a checkpoint."""
        self.chars = list(chars)
        self._ids = {ch: i for i, ch in enumerate(chars, start=len(SpecialToken))}

    @classmethod
    def from_documents(cls, documents: Iterable[str]) -> Self:
        """Build a deterministic alphabet across all documents."""
        return cls(
            sorted({ch for document in documents for ch in GRAPHEME.findall(document)})
        )

    @property
    def vocab_size(self) -> int:
        """Count both special tokens and characters."""
        return len(SpecialToken) + len(self.chars)

    def state_dict(self) -> dict:
        """Save the ordered alphabet for generation."""
        return {"type": "character", "chars": self.chars}

    def encode(self, document: str) -> list[int]:
        """Encode one document including its start and end markers."""
        ids = [self._ids.get(ch, SpecialToken.UNK) for ch in GRAPHEME.findall(document)]
        return [SpecialToken.BOS, *ids, SpecialToken.EOS]

    def decode(self, ids: Iterable[int]) -> str:
        """Recover characters up to the first EOS, skipping reserved tokens."""
        chars = []
        for token in ids:
            if token == SpecialToken.EOS:
                break
            if token >= len(SpecialToken):
                chars.append(self.chars[token - len(SpecialToken)])
        return "".join(chars)
