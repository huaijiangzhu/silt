"""Shared Unicode segmentation and reserved token IDs."""

from collections.abc import Iterable
from enum import IntEnum
from typing import Protocol

import regex

# Keep skin tones, variation selectors and joined emoji with their base.
GRAPHEME = regex.compile(r"\X")


class SpecialToken(IntEnum):
    """Stable IDs reserved in every checkpoint."""

    PAD = 0
    BOS = 1
    EOS = 2
    UNK = 3


class Tokenizer(Protocol):
    """Operations shared by document encoding, generation and checkpoint I/O."""

    @property
    def vocab_size(self) -> int: ...

    def encode(self, document: str) -> list[int]: ...

    def decode(self, ids: Iterable[int]) -> str: ...

    def state_dict(self) -> dict: ...
