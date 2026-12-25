"""Build and restore the tokenizers shared by training and generation."""

from collections.abc import Sequence

from silt.config import CharacterConfig, UnicodeBPEConfig
from silt.tokenizers.character import CharacterTokenizer
from silt.tokenizers.common import SpecialToken
from silt.tokenizers.unicode_bpe import UnicodeBPE

type Tokenizer = CharacterTokenizer | UnicodeBPE

__all__ = [
    "CharacterTokenizer",
    "SpecialToken",
    "Tokenizer",
    "UnicodeBPE",
    "fit_tokenizer",
    "restore_tokenizer",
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
        )
    return CharacterTokenizer.from_documents(all_documents)


def restore_tokenizer(meta: dict) -> Tokenizer:
    """Load the fitted tokenizer or an older character checkpoint."""
    if "tokenizer" not in meta:
        return CharacterTokenizer(meta["chars"])
    state = meta["tokenizer"]
    if state["type"] == "character":
        return CharacterTokenizer(state["chars"])
    if state["type"] == "unicode_bpe":
        return UnicodeBPE(state["alphabet"], state["merges"])
    raise ValueError("Unknown tokenizer type")
