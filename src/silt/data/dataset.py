"""Compose lazy document transforms at the PyTorch DataLoader boundary."""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import islice

import torch
from torch.utils.data import IterableDataset, Sampler

from silt.data.packing import SourceGroup
from silt.data.sampler import WeightedSampler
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


type SourceStreams = Mapping[str, Iterator[list[torch.Tensor]]]


def concatenate_sources(streams: SourceStreams) -> Iterator[SourceGroup]:
    """Read each source to completion, including partial groups."""
    index = 0
    for name, groups in streams.items():
        for samples in groups:
            yield SourceGroup(index, name, samples)
            index += 1


def mix_sources(
    streams: SourceStreams,
    *,
    token_mixture: Mapping[str, float],
    seed: int,
    num_groups: int,
) -> Iterator[SourceGroup]:
    """Draw one full group at a time. Only the selected source advances."""
    names = sorted(streams)
    weights = [token_mixture.get(name, 1.0) for name in names]
    order = WeightedSampler(weights, seed=seed)
    for index, source_index in enumerate(islice(order, num_groups)):
        name = names[source_index]
        try:
            samples = next(streams[name])
        except StopIteration as exc:
            raise ValueError(f"Source {name!r} was exhausted") from exc
        yield SourceGroup(index, name, samples)


@dataclass(frozen=True, kw_only=True)
class PackedDataset(IterableDataset[SourceGroup]):
    """Create independent document and packing iterators in the DataLoader worker."""

    sources: Mapping[str, tuple[Sequence[str], Sampler[int] | range]] = field(
        repr=False
    )
    tokenizer: Tokenizer
    context_length: int
    max_targets_per_sample: int
    split_to_fit: bool
    combine_sources: Callable[[SourceStreams], Iterator[SourceGroup]]

    def __iter__(self) -> Iterator[SourceGroup]:
        """Read only sampled rows. Packing needs neither source names nor sampling policy."""
        streams = {}
        for name, (texts, sampler) in self.sources.items():
            documents = map(texts.__getitem__, sampler)
            tokens = tokenize_documents(documents, self.tokenizer)
            streams[name] = pack_documents(
                tokens,
                context_length=self.context_length,
                max_targets_per_sample=self.max_targets_per_sample,
                split_to_fit=self.split_to_fit,
            )
        return self.combine_sources(streams)
