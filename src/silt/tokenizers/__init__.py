"""Build and restore the tokenizers shared by training and generation."""

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

from silt.config import UnicodeBPEConfig
from silt.tokenizers.common import SpecialToken, Tokenizer
from silt.tokenizers.unicode_bpe import UnicodeBPE

__all__ = [
    "SpecialToken",
    "Tokenizer",
    "UnicodeBPE",
    "fit_tokenizer",
    "load_tokenizer",
    "save_tokenizer",
    "tokenizer_from_state",
]


def fit_tokenizer(
    config: UnicodeBPEConfig, texts_by_source: Mapping[str, Iterable[str]]
) -> UnicodeBPE:
    """Fit Unicode BPE over two passes with equal weight for each training source."""
    return UnicodeBPE.fit(
        texts_by_source,
        vocab_size=config.vocab_size,
        character_coverage=config.character_coverage,
        preserve_emoji=config.preserve_emoji,
    )


def save_tokenizer(tokenizer: Tokenizer, path: Path) -> None:
    """Write the fitted state to a standalone UTF-8 JSON file."""
    path.write_text(
        json.dumps(tokenizer.state_dict(), ensure_ascii=False), encoding="utf-8"
    )


def load_tokenizer(path: Path) -> UnicodeBPE:
    """Read a fitted tokenizer independently of the training run."""
    return tokenizer_from_state(json.loads(path.read_text(encoding="utf-8")))


def tokenizer_from_state(state: dict) -> UnicodeBPE:
    """Construct a tokenizer from its own serialized state."""
    if state["type"] == "unicode_bpe":
        return UnicodeBPE(state["alphabet"], state["merges"])
    raise ValueError("Unknown tokenizer type")
