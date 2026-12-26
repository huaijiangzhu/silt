"""Build and restore the tokenizers shared by training and generation."""

import json
from collections.abc import Sequence
from pathlib import Path

from silt.config import CharacterConfig, UnicodeBPEConfig
from silt.tokenizers.character import CharacterTokenizer
from silt.tokenizers.common import SpecialToken, Tokenizer
from silt.tokenizers.unicode_bpe import UnicodeBPE

__all__ = [
    "CharacterTokenizer",
    "SpecialToken",
    "Tokenizer",
    "UnicodeBPE",
    "fit_tokenizer",
    "load_tokenizer",
    "save_tokenizer",
    "tokenizer_from_state",
]


def fit_tokenizer(
    config: CharacterConfig | UnicodeBPEConfig,
    *,
    train_documents: Sequence[str],
    all_documents: Sequence[str],
) -> Tokenizer:
    """Learn BPE on training texts or reproduce the original shared alphabet."""
    if isinstance(config, UnicodeBPEConfig):
        return UnicodeBPE.fit(
            train_documents,
            vocab_size=config.vocab_size,
            character_coverage=config.character_coverage,
            preserve_emoji=config.preserve_emoji,
        )
    return CharacterTokenizer.from_documents(all_documents)


def save_tokenizer(tokenizer: Tokenizer, path: Path) -> None:
    """Write the fitted state to a standalone UTF-8 JSON file."""
    path.write_text(
        json.dumps(tokenizer.state_dict(), ensure_ascii=False), encoding="utf-8"
    )


def load_tokenizer(path: Path) -> Tokenizer:
    """Read a fitted tokenizer independently of the training run."""
    return tokenizer_from_state(json.loads(path.read_text(encoding="utf-8")))


def tokenizer_from_state(state: dict) -> Tokenizer:
    """Construct a tokenizer from its own serialized state."""
    if state["type"] == "character":
        return CharacterTokenizer(state["chars"])
    if state["type"] == "unicode_bpe":
        return UnicodeBPE(state["alphabet"], state["merges"])
    raise ValueError("Unknown tokenizer type")
