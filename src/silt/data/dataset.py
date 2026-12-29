"""Compose lazy document transforms at the PyTorch DataLoader boundary."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

import torch
from torch.utils.data import IterableDataset, Sampler

from silt.data.packing import SourceGroup
from silt.tokenizers import Tokenizer


def tokenize_documents(
    documents: Iterable[str], tokenizer: Tokenizer
) -> Iterator[torch.Tensor]:
    """Encode one complete document at a time, including BOS and EOS."""
    for text in documents:
        yield torch.tensor(tokenizer.encode(text), dtype=torch.long)


def pack_documents(
    documents: Iterable[torch.Tensor],
    *,
    context_length: int,
    max_targets_per_sample: int,
    split_to_fit: bool,
) -> Iterator[list[torch.Tensor]]:
    """Carry the last target across cuts and keep the final partial group.

    With split_to_fit, cut a sample to fill the remaining space. Otherwise,
    start a fresh group when the next sample would not fit.
    """
    if not 0 < max_targets_per_sample <= context_length:
        raise ValueError("Sample limit must be positive and fit the context")
    samples = []
    remaining = context_length
    for tokens in documents:
        start = 0
        while start < len(tokens) - 1:
            count = min(len(tokens) - 1 - start, max_targets_per_sample)
            if count > remaining and not split_to_fit:
                yield samples
                samples = []
                remaining = context_length
            count = min(count, remaining)
            samples.append(tokens[start : start + count + 1])
            start += count
            remaining -= count
            if remaining == 0:
                yield samples
                samples = []
                remaining = context_length
    if samples:
        yield samples


@dataclass(frozen=True, kw_only=True)
class PackedDataset(IterableDataset[SourceGroup]):
    """Read each source in order, or draw one group per source sampler index.

    Source indices follow the iteration order of `sources`. Each reader owns
    its document cursors and any partially consumed documents.
    """

    sources: Mapping[str, tuple[Sequence[str], Sampler[int] | range]] = field(
        repr=False
    )
    tokenizer: Tokenizer
    context_length: int
    max_targets_per_sample: int
    split_to_fit: bool
    source_sampler: Sampler[int] | None = None

    def __iter__(self) -> Iterator[SourceGroup]:
        """Advance only the chosen source and number groups in delivery order."""
        streams = []
        for name, (texts, document_sampler) in self.sources.items():
            documents = map(texts.__getitem__, document_sampler)
            tokens = tokenize_documents(documents, self.tokenizer)
            packed = pack_documents(
                tokens,
                context_length=self.context_length,
                max_targets_per_sample=self.max_targets_per_sample,
                split_to_fit=self.split_to_fit,
            )
            streams.append((name, packed))

        if self.source_sampler is None:
            groups = ((name, samples) for name, stream in streams for samples in stream)
        else:
            selected = (streams[i] for i in self.source_sampler)
            groups = ((name, next(stream, None)) for name, stream in selected)

        for index, (name, samples) in enumerate(groups):
            if samples is None:
                raise ValueError(f"Source {name!r} was exhausted")
            yield SourceGroup(index, name, samples)
