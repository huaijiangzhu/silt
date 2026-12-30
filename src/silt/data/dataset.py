"""Read independent samples lazily from each source in a PyTorch worker."""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

import torch
from torch.utils.data import IterableDataset, Sampler

from silt.data.packing import PackedBatch
from silt.tokenizers import Tokenizer


def tokenize_documents(
    documents: Iterable[str], tokenizer: Tokenizer
) -> Iterator[torch.Tensor]:
    """Encode one complete document at a time, including BOS and EOS."""
    for text in documents:
        yield torch.tensor(tokenizer.encode(text), dtype=torch.long)


class SampleReader:
    """Consume a source by target count, retaining the unfinished document."""

    def __init__(
        self, documents: Iterable[torch.Tensor], *, max_targets_per_sample: int
    ) -> None:
        """Limit each independent attention segment, regardless of the read size."""
        if max_targets_per_sample <= 0:
            raise ValueError("max_targets_per_sample must be positive")
        self.documents = iter(documents)
        self.max_targets_per_sample = max_targets_per_sample
        self.remaining: torch.Tensor | None = None

    def read_samples(
        self, token_budget: int, *, split_to_fit: bool
    ) -> list[torch.Tensor]:
        """Carry the last target across cuts and keep samples within one document.

        Split to fill an exact quota, or stop before the next whole sample
        would overflow a nonempty batch. An oversized sample then runs alone.
        """
        samples = []
        while token_budget > 0:
            if self.remaining is None:
                self.remaining = next(self.documents, None)
            tokens = self.remaining
            if tokens is None:
                if split_to_fit:
                    raise ValueError("Source exhausted before filling its token budget")
                break
            count = min(len(tokens) - 1, self.max_targets_per_sample)
            if split_to_fit:
                count = min(count, token_budget)
            elif samples and count > token_budget:
                break
            samples.append(tokens[: count + 1])
            self.remaining = tokens[count:] if count < len(tokens) - 1 else None
            token_budget -= count
        return samples


@dataclass(frozen=True, kw_only=True)
class PackedDataset(IterableDataset[PackedBatch]):
    """Give each pass its own lazy source readers and batch iterator."""

    sources: Mapping[str, tuple[Sequence[str], Sampler[int] | range]] = field(
        repr=False
    )
    tokenizer: Tokenizer
    max_targets_per_sample: int
    read_batches: Callable[[Mapping[str, SampleReader]], Iterator[PackedBatch]]

    def __iter__(self) -> Iterator[PackedBatch]:
        """Start fresh document cursors inside the worker."""
        readers = {}
        for name, (texts, document_sampler) in self.sources.items():
            documents = map(texts.__getitem__, document_sampler)
            readers[name] = SampleReader(
                tokenize_documents(documents, self.tokenizer),
                max_targets_per_sample=self.max_targets_per_sample,
            )
        return self.read_batches(readers)
