"""Build and restore the tokenizers shared by training and generation."""

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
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
    config: UnicodeBPEConfig, *, train_documents: Sequence[str]
) -> UnicodeBPE:
    """Learn Unicode BPE from the training split alone."""
    return UnicodeBPE.fit(
        train_documents,
        vocab_size=config.vocab_size,
        character_coverage=config.character_coverage,
        preserve_emoji=config.preserve_emoji,
    )


def save_tokenizer(tokenizer: Tokenizer, path: Path) -> None:
    """Write the fitted state to a standalone UTF-8 JSON file."""
    path.write_text(
        json.dumps(tokenizer.state_dict(), ensure_ascii=False), encoding="utf-8"
    )


@dataclass(frozen=True)
class _LegacyAlphabet:
    """Decode old checkpoint IDs for generation without fitting a character model."""

    chars: list[str]

    @property
    def vocab_size(self) -> int:
        """Include reserved IDs in the checkpoint vocabulary size."""
        return len(SpecialToken) + len(self.chars)

    def decode(self, ids: Iterable[int]) -> str:
        """Read saved characters in order until EOS."""
        text = []
        for token in ids:
            if token == SpecialToken.EOS:
                break
            if token >= len(SpecialToken):
                text.append(self.chars[token - len(SpecialToken)])
        return "".join(text)


def load_tokenizer(path: Path) -> UnicodeBPE | _LegacyAlphabet:
    """Read a fitted tokenizer independently of the training run."""
    return tokenizer_from_state(json.loads(path.read_text(encoding="utf-8")))


def tokenizer_from_state(state: dict) -> UnicodeBPE | _LegacyAlphabet:
    """Construct a tokenizer from its own serialized state."""
    if state["type"] == "character":
        return _LegacyAlphabet(state["chars"])
    if state["type"] == "unicode_bpe":
        return UnicodeBPE(state["alphabet"], state["merges"])
    raise ValueError("Unknown tokenizer type")
