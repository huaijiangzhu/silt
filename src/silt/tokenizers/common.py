"""Shared Unicode segmentation and reserved token IDs."""

from enum import IntEnum

import regex

# Keep skin tones, variation selectors and joined emoji with their base.
GRAPHEME = regex.compile(r"\X")


class SpecialToken(IntEnum):
    """Stable IDs reserved in every checkpoint."""

    PAD = 0
    BOS = 1
    EOS = 2
    UNK = 3
