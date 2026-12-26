"""Learn BPE merges within runs of Han, Latin, decimal digits and punctuation."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from heapq import heapify, heappop, heappush
from itertools import pairwise
from typing import Self

import regex

from silt.tokenizers.common import GRAPHEME, SpecialToken

BYTE_START = len(SpecialToken)
ALPHABET_START = BYTE_START + 256
type Pair = tuple[int, int]
type Word = tuple[int, ...]

# Match whole graphemes by their base, including flags and keycaps but not bare digits.
_EMOJI_PATTERN = regex.compile(
    r"[\p{Extended_Pictographic}\p{Regional_Indicator}\p{Emoji_Modifier}]|[0-9#*]\uFE0F?\u20E3"
)

_MERGE_CLASS_PATTERN = regex.compile(
    r"(?P<han>\p{Han})|(?P<latin>\p{Latin})|(?P<digits>\p{Nd})|(?P<punctuation>\p{P})"
)


def _training_runs(text: str, alphabet: dict[str, int]) -> Iterator[Word]:
    """Group like graphemes and allow one leading ASCII space on Latin runs."""
    run = []
    previous = None
    for grapheme in GRAPHEME.findall(text):
        token = alphabet.get(grapheme)
        match = _MERGE_CLASS_PATTERN.match(grapheme)
        kind = match.lastgroup if match else None
        if token is None or _EMOJI_PATTERN.match(grapheme):
            kind = None
        elif grapheme == " ":
            kind = "space"

        same_class = kind == previous and kind != "space"
        joins_latin = previous == "space" and kind == "latin"
        if not (same_class or joins_latin):
            if len(run) > 1:
                yield tuple(run)
            run.clear()
        if kind is not None and token is not None:
            run.append(token)
        previous = kind
    if len(run) > 1:
        yield tuple(run)


def _segments(text: str, alphabet: dict[str, int]) -> Iterator[Word]:
    """Yield mergeable runs and isolated tokens, preserving every input byte."""
    run = []
    for grapheme in GRAPHEME.findall(text):
        token = alphabet.get(grapheme)
        if token is not None and not _EMOJI_PATTERN.match(grapheme):
            run.append(token)
            continue
        if run:
            yield tuple(run)
            run.clear()
        if token is None:
            for byte in grapheme.encode("utf-8"):
                yield (BYTE_START + byte,)
        else:
            yield (token,)
    if run:
        yield tuple(run)


def _merge(word: Word, pair: Pair, token: int) -> Word:
    """Replace all non-overlapping occurrences from left to right."""
    result = []
    i = 0
    while i < len(word):
        if word[i : i + 2] == pair:
            result.append(token)
            i += 2
        else:
            result.append(word[i])
            i += 1
    return tuple(result)


def _learn_merges(words: Counter[Word], start: int, limit: int) -> list[Pair]:
    """Recount only runs containing the winning pair, breaking ties by token ID."""
    runs = list(words)
    weights = list(words.values())
    counts: Counter[Pair] = Counter()
    locations: dict[Pair, set[int]] = defaultdict(set)
    for i, run in enumerate(runs):
        for pair in pairwise(run):
            counts[pair] += weights[i]
            locations[pair].add(i)
    queue = [(-n, pair) for pair, n in counts.items() if n >= 2]
    heapify(queue)
    merges = []
    while queue and start + len(merges) < limit:
        negative_count, winner = heappop(queue)
        if counts[winner] != -negative_count:
            continue  # A previous merge invalidated this heap entry.
        token = start + len(merges)
        merges.append(winner)
        changed = set()
        for i in list(locations[winner]):
            for pair in pairwise(runs[i]):
                counts[pair] -= weights[i]
                locations[pair].discard(i)
                changed.add(pair)
            runs[i] = _merge(runs[i], winner, token)
            for pair in pairwise(runs[i]):
                counts[pair] += weights[i]
                locations[pair].add(i)
                changed.add(pair)
        for pair in changed:
            if counts[pair] >= 2:
                heappush(queue, (-counts[pair], pair))
    return merges


class UnicodeBPE:
    """Keep frequent graphemes and emit UTF-8 bytes for everything outside the alphabet."""

    def __init__(self, alphabet: Sequence[str], merges: Sequence[Pair]) -> None:
        """Rebuild byte strings in merge order from the saved vocabulary."""
        self.alphabet = list(alphabet)
        self._ids = {g: i for i, g in enumerate(alphabet, ALPHABET_START)}
        self._pieces = [b""] * BYTE_START + [bytes([b]) for b in range(256)]
        self._pieces.extend(g.encode("utf-8") for g in alphabet)
        self._ranks: dict[Pair, int] = {}
        for a, b in merges:
            self._ranks[a, b] = len(self._pieces)
            self._pieces.append(self._pieces[a] + self._pieces[b])

    @classmethod
    def fit(
        cls,
        documents: Sequence[str],
        *,
        vocab_size: int,
        character_coverage: float,
        preserve_emoji: bool = False,
    ) -> Self:
        """Fit on training documents only, reserving all byte IDs before merges."""
        counts = Counter(g for text in documents for g in GRAPHEME.findall(text))
        target = counts.total() * character_coverage
        covered = 0
        alphabet = []
        for unit in sorted(counts, key=lambda g: (-counts[g], g)):
            if covered < target:
                alphabet.append(unit)
                covered += counts[unit]
            elif preserve_emoji and _EMOJI_PATTERN.match(unit):
                alphabet.append(unit)
        start = ALPHABET_START + len(alphabet)
        if start > vocab_size:
            raise ValueError(f"Training alphabet requires vocab_size >= {start}")
        ids = {g: i for i, g in enumerate(alphabet, ALPHABET_START)}
        words = Counter(run for text in documents for run in _training_runs(text, ids))
        return cls(alphabet, _learn_merges(words, start, vocab_size))

    @property
    def vocab_size(self) -> int:
        """Return the actual size, which can be below the requested cap."""
        return len(self._pieces)

    def state_dict(self) -> dict:
        """Save the alphabet and ranked pairs. Token IDs follow list order."""
        return {
            "type": "unicode_bpe",
            "alphabet": self.alphabet,
            "merges": list(self._ranks),
        }

    def encode(self, document: str) -> list[int]:
        """Replay saved merges, including cross-class pairs in older vocabularies."""
        ids = [int(SpecialToken.BOS)]
        for run in _segments(document, self._ids):
            while len(run) > 1:
                rank, pair = min(
                    (self._ranks.get(p, self.vocab_size), p) for p in pairwise(run)
                )
                if rank == self.vocab_size:
                    break
                run = _merge(run, pair, rank)
            ids.extend(run)
        return [*ids, SpecialToken.EOS]

    def decode(self, ids: Iterable[int]) -> str:
        """Reassemble fallback sequences before decoding UTF-8."""
        output = bytearray()
        for token in ids:
            if token == SpecialToken.EOS:
                break
            output.extend(self._pieces[token])
        return output.decode("utf-8", errors="replace")
