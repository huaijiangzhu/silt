import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from tokenizer import CharacterTokenizer, SpecialToken


class TokenizerTest(unittest.TestCase):
    """Check grapheme boundaries and token IDs."""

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
