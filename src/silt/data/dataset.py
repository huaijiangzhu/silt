"""Encode sampled text in workers and cut samples in the consuming process."""

from collections.abc import Iterable
from dataclasses import dataclass

from torch.utils.data import Dataset

from silt.tokenizers import Tokenizer


@dataclass(frozen=True)
class TokenizedDocuments(Dataset[list[int]]):
    """Use text as the lookup key so spawned workers only receive sampled rows."""

    tokenizer: Tokenizer

    def __getitem__(self, text: str) -> list[int]:
        """Encode a complete document with its own BOS and EOS."""
        return self.tokenizer.encode(text)


class SampleReader:
    """Consume a source by target count, retaining the unfinished document."""

    def __init__(
        self, documents: Iterable[list[int]], *, max_targets_per_sample: int
    ) -> None:
        """Limit each independent attention segment, regardless of the read size."""
        if max_targets_per_sample <= 0:
            raise ValueError("max_targets_per_sample must be positive")
        self.documents = iter(documents)
        self.max_targets_per_sample = max_targets_per_sample
        self.document: list[int] = []
        self.start = 0

    def read_samples(self, token_budget: int, *, split_to_fit: bool) -> list[list[int]]:
        """Carry the last target across cuts and keep samples within one document.

        Split to fill an exact quota, or stop before the next whole sample
        would overflow a nonempty batch. An oversized sample then runs alone.
        """
        samples = []
        while token_budget > 0:
            if self.start >= len(self.document) - 1:
                self.document = next(self.documents, [])
                self.start = 0
                if not self.document:
                    if split_to_fit:
                        raise ValueError(
                            "Source exhausted before filling its token budget"
                        )
                    break
            count = min(
                len(self.document) - self.start - 1, self.max_targets_per_sample
            )
            if split_to_fit:
                count = min(count, token_budget)
            elif samples and count > token_budget:
                break
            # Advance a cursor instead of copying the entire unread suffix at every cut.
            end = self.start + count
            samples.append(self.document[self.start : end + 1])
            self.start = end
            token_budget -= count
        return samples
