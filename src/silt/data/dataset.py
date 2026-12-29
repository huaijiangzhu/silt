"""Read documents and mix packed groups from multiple sources."""

from collections.abc import Iterator, Mapping, Sequence

import torch
from torch.utils.data import Dataset, IterableDataset, Sampler, SequentialSampler

from silt.data.packing import SourceGroup
from silt.tokenizers import Tokenizer


class DocumentDataset(Dataset[torch.Tensor]):
    """Keep raw texts in source order and encode only the requested rows."""

    def __init__(self, documents: Sequence[str], tokenizer: Tokenizer) -> None:
        """Share the split's texts without copying them or building a token cache."""
        self.texts = documents
        self._tokenizer = tokenizer

    def __len__(self) -> int:
        """Count documents before sampling or splitting."""
        return len(self.texts)

    def __getitem__(self, index: int) -> torch.Tensor:
        """Encode a complete document including BOS and EOS before any cuts."""
        ids = self._tokenizer.encode(self.texts[index])
        return torch.tensor(ids, dtype=torch.long)


class PackedDataset(IterableDataset[SourceGroup]):
    """Pack documents from one source into groups of at most context_length targets.

    Each cut carries the last target into the next sample as its first input.
    Set split_to_fit to cut at group boundaries as well as the sample limit.
    Otherwise start a new group when the next sample does not fit.
    """

    def __init__(
        self,
        source: str,
        documents: DocumentDataset | Sequence[torch.Tensor],
        *,
        context_length: int,
        max_targets_per_sample: int,
        split_to_fit: bool,
        sampler: Sampler[int] | None = None,
    ) -> None:
        """Read documents in order unless a sampler supplies the indices."""
        if not 0 < max_targets_per_sample <= context_length:
            raise ValueError("Sample limit must be positive and fit the context")
        self.source = source
        self.documents = documents
        self.sampler = SequentialSampler(documents) if sampler is None else sampler
        self.context_length = context_length
        self.max_targets_per_sample = max_targets_per_sample
        self.split_to_fit = split_to_fit

    def __iter__(self) -> Iterator[SourceGroup]:
        """Yield each transition once per document draw, including the final partial group."""
        samples = []
        remaining = self.context_length
        for index in self.sampler:
            tokens = self.documents[index]
            start = 0
            while start < len(tokens) - 1:
                count = min(len(tokens) - 1 - start, self.max_targets_per_sample)
                if count > remaining and not self.split_to_fit:
                    yield self.source, samples
                    samples = []
                    remaining = self.context_length
                count = min(count, remaining)
                samples.append(tokens[start : start + count + 1])
                start += count
                remaining -= count
                if remaining == 0:
                    yield self.source, samples
                    samples = []
                    remaining = self.context_length
        if samples:
            yield self.source, samples


class MixtureDataset(IterableDataset[SourceGroup]):
    """Draw a fixed number of packed groups, advancing only the chosen source.

    When all groups contain the same number of targets, the weights
    determine each source's expected share of target tokens.
    """

    def __init__(
        self,
        datasets: Sequence[PackedDataset],
        *,
        weights: Mapping[str, float],
        seed: int,
        num_groups: int,
    ) -> None:
        """Match weights by source name and default unspecified weights to one."""
        if not datasets:
            raise ValueError("Need at least one source")
        self.datasets = sorted(datasets, key=lambda dataset: dataset.source)
        self.weights = torch.tensor(
            [weights.get(dataset.source, 1.0) for dataset in self.datasets],
            dtype=torch.float64,
        )
        if not torch.isfinite(self.weights).all() or (self.weights <= 0).any():
            raise ValueError("Source weights must be positive and finite")
        self.seed = seed
        self.num_groups = num_groups

    def __iter__(self) -> Iterator[SourceGroup]:
        """Draw source indices in bulk without reading ahead from any dataset."""
        rng = torch.Generator().manual_seed(self.seed)
        streams = [iter(dataset) for dataset in self.datasets]
        draws_per_call = 1024
        for start in range(0, self.num_groups, draws_per_call):
            choices = torch.multinomial(
                self.weights, draws_per_call, replacement=True, generator=rng
            )
            remaining = self.num_groups - start
            for index in choices[:remaining].tolist():
                try:
                    yield next(streams[index])
                except StopIteration as exc:
                    source = self.datasets[index].source
                    raise ValueError(f"Source {source!r} was exhausted") from exc
