"""Unicode BPE fitting, fallback and generation invariants."""

import json
import unittest

import torch
from pydantic import ValidationError

from silt.config import UnicodeBPEConfig
from silt.inference.utf8 import mask_invalid_utf8
from silt.tokenizers import (
    SpecialToken,
    UnicodeBPE,
    fit_tokenizer,
    tokenizer_from_state,
)
from silt.tokenizers.unicode_bpe import ALPHABET_START, BYTE_START


class UnicodeBPETest(unittest.TestCase):
    """Fit small vocabularies with known token boundaries."""

    def test_training_alphabet(self) -> None:
        """A validation-only grapheme must fall back to bytes even at full coverage."""
        tokenizer = fit_tokenizer(
            UnicodeBPEConfig(type="unicode_bpe", vocab_size=300, character_coverage=1),
            {"chat": ["甲"]},
        )
        self.assertEqual(tokenizer.vocab_size, ALPHABET_START + 1)
        self.assertEqual(
            tokenizer.encode("乙")[1:-1], [BYTE_START + b for b in "乙".encode()]
        )

    def test_equal_source_coverage(self) -> None:
        """A long source and a single emoji each contribute half the alphabet mass."""
        tokenizer = UnicodeBPE.fit(
            {"small": ["👩🏾‍💻"], "large": ["a" * 100] * 50},
            vocab_size=300,
            character_coverage=0.5,
        )
        # A tie goes to "a" in Unicode order. Counting code points would favor the emoji.
        self.assertEqual(tokenizer.alphabet, ["a"])
        tokenizer = UnicodeBPE.fit(
            {"long": ["z" * 100], "short": ["a"]},
            vocab_size=300,
            character_coverage=0.5,
        )
        self.assertEqual(tokenizer.alphabet, ["a"])

    def test_equal_source_merges(self) -> None:
        """Rank pairs by occurrences per source grapheme across multiple merges."""
        large = ["abcdef"] * 100
        small = ["xyz"] * 2
        for sources in (
            {"large": large, "small": small},
            {"small": small, "large": large * 2},
        ):
            tokenizer = UnicodeBPE.fit(
                sources, vocab_size=ALPHABET_START + 9 + 2, character_coverage=1
            )
            # "xy" and then "xy" + "z" each score 1/3. Each large-source pair scores 1/6.
            self.assertEqual(len(tokenizer.encode("xyz")), 3)
            self.assertEqual(len(tokenizer.encode("abcdef")), 8)

    def test_source_weight_does_not_duplicate_occurrences(self) -> None:
        """Even a heavily weighted pair must occur at least twice."""
        tokenizer = UnicodeBPE.fit(
            {"large": ["abcd"] * 100, "small": ["xy"]},
            vocab_size=300,
            character_coverage=1,
        )
        self.assertEqual(len(tokenizer.encode("xy")), 4)
        self.assertEqual(len(tokenizer.encode("abcd")), 3)

    def test_alphabet_and_bytes(self) -> None:
        """Keep a frequent emoji intact and round-trip rare and unseen Unicode."""
        emoji = "👩🏾‍💻"
        tok = UnicodeBPE.fit(
            {"chat": [emoji * 4 + "甲"]}, vocab_size=300, character_coverage=0.8
        )
        self.assertEqual(tok.alphabet, [emoji])
        self.assertEqual(tok.encode(emoji), [1, ALPHABET_START, 2])
        self.assertEqual(
            tok.encode("甲")[1:-1], [BYTE_START + b for b in "甲".encode()]
        )
        for text in [
            "",
            "ß  Ａ\n\n!",
            "🇩🇪\u200d🚀",
            "e\u0301é",
            "\x00\t" + emoji + "🧋",
        ]:
            ids = tok.encode(text)
            self.assertNotIn(SpecialToken.UNK, ids)
            self.assertEqual(tok.decode(ids), text)

    def test_preserve_training_emoji(self) -> None:
        """Reserve rare emoji clusters without admitting bare digits or held-out emoji."""
        emoji = ["😂", "👍🏻", "❤️", "🇩🇪", "👨‍👩‍👧‍👦", "1️⃣", "#️⃣"]
        text = "甲" * 100 + "1#*乙" + "".join(emoji)
        config = UnicodeBPEConfig(
            type="unicode_bpe",
            vocab_size=300,
            character_coverage=0.8,
            preserve_emoji=True,
        )
        tok = fit_tokenizer(config, {"chat": [text]})
        restored = tokenizer_from_state(json.loads(json.dumps(tok.state_dict())))
        self.assertCountEqual(restored.alphabet, ["甲", *emoji])
        for unit in emoji:
            ids = tok.encode(unit)[1:-1]
            self.assertEqual(len(ids), 1)
            self.assertEqual(restored.encode(unit * 3)[1:-1], ids * 3)
        self.assertEqual(
            restored.encode("🫠")[1:-1], [BYTE_START + b for b in "🫠".encode()]
        )
        self.assertEqual(restored.decode(tok.encode(text)), text)

    def test_emoji_budget(self) -> None:
        """Use a merge slot for a rare emoji only when requested."""
        docs = ["甲甲甲甲😂"]
        baseline = UnicodeBPE.fit(
            {"chat": docs}, vocab_size=262, character_coverage=0.8
        )
        self.assertEqual(baseline.alphabet, ["甲"])
        self.assertEqual(len(baseline.encode("甲甲")), 3)
        tok = UnicodeBPE.fit(
            {"chat": docs}, vocab_size=262, character_coverage=0.8, preserve_emoji=True
        )
        self.assertEqual(tok.vocab_size, baseline.vocab_size)
        self.assertEqual(tok.alphabet, ["甲", "😂"])
        self.assertEqual(len(tok.encode("甲甲")), 4)
        with self.assertRaisesRegex(ValueError, "262"):
            UnicodeBPE.fit(
                {"chat": docs},
                vocab_size=261,
                character_coverage=0.8,
                preserve_emoji=True,
            )

    def test_ranked_merges(self) -> None:
        """Merge frequent pairs first, resolving repeats left to right."""
        docs = ["aaaaa", "aaaaa", "aaaa", "ab"]
        tok = UnicodeBPE.fit({"chat": docs}, vocab_size=264, character_coverage=1)
        self.assertEqual(tok.vocab_size, 264)
        self.assertEqual(tok.encode("aaaaa"), [1, 263, 260, 2])
        self.assertEqual(tok.encode("ab"), [1, 260, 261, 2])
        self.assertEqual(tok.decode(tok.encode("aaaaab")), "aaaaab")

    def test_boundaries_and_reload(self) -> None:
        """Keep classes separate and preserve whitespace across a reload."""
        docs = ["学习Bücher 233？！\n"] * 3 + ["abc", "def"]
        tok = UnicodeBPE.fit({"chat": docs}, vocab_size=320, character_coverage=1)
        self.assertLess(tok.vocab_size, 320)
        state = json.loads(json.dumps(tok.state_dict()))
        restored = tokenizer_from_state(state)
        for t in docs + ["学习Bücher🍞"]:
            self.assertEqual(restored.encode(t), tok.encode(t))
            self.assertEqual(restored.decode(tok.encode(t)), t)
        self.assertEqual(
            [tok.decode([i]) for i in tok.encode(docs[0])[1:-1]],
            ["学习", "Bücher", " ", "233", "？！", "\n"],
        )
        self.assertEqual(len(tok.encode("abcdef")), 8)
        other = UnicodeBPE.fit(
            {"chat": docs[::-1]}, vocab_size=320, character_coverage=1
        )
        self.assertEqual(other.state_dict(), tok.state_dict())

    def test_latin_prefix(self) -> None:
        """Attach only the last space to a Latin run, preserving grapheme clusters."""
        text = "我  Bu\u0308cher 你\tOK 12! 1️⃣"
        tok = UnicodeBPE.fit({"chat": [text] * 3}, vocab_size=320, character_coverage=1)
        self.assertEqual(
            [tok.decode([i]) for i in tok.encode(text)[1:-1]],
            [
                "我",
                " ",
                " Bu\u0308cher",
                " ",
                "你",
                "\t",
                "OK",
                " ",
                "12",
                "!",
                " ",
                "1️⃣",
            ],
        )

    def test_replay_merge_order(self) -> None:
        """Encoding follows the supplied merges without rerunning fitting rules."""
        start = ALPHABET_START
        tok = UnicodeBPE(["A", "醇"], [(start, start + 1)])
        self.assertEqual(tok.encode("A醇"), [1, start + 2, 2])

    def test_hard_boundaries(self) -> None:
        """Keep repeated emoji, document edges and special tokens out of merges."""
        docs = ["aa😂😂bb"] * 4
        tok = UnicodeBPE.fit({"chat": docs}, vocab_size=320, character_coverage=1)
        ids = tok.encode(docs[0])
        self.assertEqual(ids[0], SpecialToken.BOS)
        self.assertEqual(ids[-1], SpecialToken.EOS)
        self.assertEqual([tok.decode([i]) for i in ids[1:-1]], ["aa", "😂", "😂", "bb"])
        self.assertEqual(tok.encode("bbaa")[1:-1], [ids[-2], ids[1]])

    def test_byte_boundaries(self) -> None:
        """No merge may cross an excluded grapheme or consume its bytes."""
        tok = UnicodeBPE.fit(
            {"chat": ["aa甲aa"] * 4}, vocab_size=300, character_coverage=0.8
        )
        self.assertEqual(tok.vocab_size, ALPHABET_START + 2)
        self.assertEqual(len(tok.encode("aa甲aa")), 7)

    def test_invalid_settings(self) -> None:
        """Reject invalid coverage and budgets that cannot fit the alphabet."""
        for size, coverage in [(260, 1), (300, 0), (300, 1.01)]:
            with self.assertRaises(ValidationError):
                UnicodeBPEConfig(
                    type="unicode_bpe", vocab_size=size, character_coverage=coverage
                )
        with self.assertRaisesRegex(ValueError, "262"):
            UnicodeBPE.fit({"chat": ["ab"]}, vocab_size=261, character_coverage=1)


class ByteGenerationTest(unittest.TestCase):
    """Prevent invalid fallback byte sequences during autoregressive sampling."""

    def test_prefixes(self) -> None:
        """Check every possible next byte against the Python UTF-8 decoder."""
        import codecs

        for prefix in [
            b"",
            b"\xc2",
            b"\xe0",
            b"\xed",
            b"\xf0",
            b"\xf4",
            b"\xf0\x90",
            b"\xf0\x90\x80",
            "🙃".encode(),
        ]:
            ids = torch.tensor([[1] + [BYTE_START + b for b in prefix]])
            logits = torch.zeros(1, ALPHABET_START + 1)
            mask_invalid_utf8(logits, ids, 4)
            pending = codecs.utf_8_decode(prefix)[1] != len(prefix)
            self.assertEqual(logits[0, SpecialToken.EOS].isfinite().item(), not pending)
            self.assertEqual(logits[0, -1].isfinite().item(), not pending)
            for byte in range(256):
                try:
                    # The incremental decoder buffers ED A0 until byte three.
                    # Finish a pending scalar to reject surrogate prefixes too.
                    candidate = prefix + bytes([byte])
                    if prefix == b"\xed":
                        candidate += b"\x80"
                    codecs.utf_8_decode(candidate)
                    valid = True
                except UnicodeDecodeError:
                    valid = False
                self.assertEqual(logits[0, BYTE_START + byte].isfinite().item(), valid)

    def test_context_limit(self) -> None:
        """Reject lead bytes without room for their continuation bytes."""
        for remaining in range(1, 5):
            logits = torch.zeros(1, ALPHABET_START)
            mask_invalid_utf8(logits, torch.tensor([[1]]), remaining)
            for ch in "aß字🧊":
                encoded = ch.encode()
                self.assertEqual(
                    logits[0, BYTE_START + encoded[0]].isfinite().item(),
                    len(encoded) <= remaining,
                )
