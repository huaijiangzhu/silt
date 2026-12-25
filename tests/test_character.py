import unittest

from silt.config import CharacterConfig
from silt.tokenizers import (
    CharacterTokenizer,
    SpecialToken,
    fit_tokenizer,
    restore_tokenizer,
)


class CharacterTokenizerTest(unittest.TestCase):
    """Check grapheme boundaries and token IDs."""

    def test_shared_alphabet(self) -> None:
        """Keep validation-only graphemes in the original character baseline."""
        tokenizer = fit_tokenizer(
            CharacterConfig(), train_documents=["甲"], all_documents=["甲", "乙"]
        )
        restored = restore_tokenizer({"tokenizer": tokenizer.state_dict()})
        self.assertEqual(restored.decode(restored.encode("乙")), "乙")
        self.assertEqual(restored.vocab_size, 6)

    def test_tokenizer(self) -> None:
        """Preserve checkpoint order and ignore special tokens when decoding."""
        tokenizer = CharacterTokenizer(["乙", "甲"])
        self.assertEqual(tokenizer.vocab_size, 6)
        self.assertEqual(tokenizer.encode("甲乙?"), [1, 5, 4, 3, 2])
        self.assertEqual(tokenizer.decode([1, 5, 4, 3, 2, 4, 0]), "甲乙")
        document = "甲乙🙂"
        tokenizer = CharacterTokenizer.from_documents([document])
        self.assertEqual(tokenizer.decode(tokenizer.encode(document)), document)

    def test_grapheme_tokens(self) -> None:
        """Keep each emoji intact through encoding and checkpoint restoration."""
        units = ["甲", "🤦🏻‍♂️", "❤️", "❄️", "🇵🇸", "👩‍💻", "😉", "😉", "！"]
        document = "".join(units)
        tokenizer = CharacterTokenizer.from_documents([document])
        restored = CharacterTokenizer(tokenizer.chars)
        ids = restored.encode(document)
        self.assertEqual(len(ids), len(units) + 2)
        self.assertEqual([restored.decode([i]) for i in ids[1:-1]], units)
        self.assertEqual(
            restored.encode("🤦🏽‍♂️"),
            [SpecialToken.BOS, SpecialToken.UNK, SpecialToken.EOS],
        )
