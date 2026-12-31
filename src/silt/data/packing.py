"""Pack shifted pairs and record the boundaries between independent samples."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from typing import Self

import torch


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


@dataclass(frozen=True)
class PackedBatch:
    """Aligned next-token pairs and input positions, restarting at zero per sample."""

    input_ids: torch.Tensor
    target_ids: torch.Tensor
    positions_in_sample: torch.Tensor
    tokens_by_source: dict[str, int] = field(default_factory=dict)

    @property
    def num_targets(self) -> int:
        """Count original next-token targets, including EOS."""
        return self.target_ids.numel()

    @cached_property
    def sample_offsets(self) -> torch.Tensor:
        """Recover boundaries on demand for CPU block construction."""
        (starts,) = torch.where(self.positions_in_sample == 0)
        return torch.cat((starts, starts.new_tensor([self.num_targets])))

    def _tensor_fields(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Visit stored tensors only, excluding metadata and cached properties."""
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, torch.Tensor):
                yield item.name, value

    def to(self, device: str | torch.device, *, non_blocking: bool = False) -> Self:
        """Transfer the stored tensors and retain this batch's metadata."""
        tensors = {
            name: tensor.to(device, non_blocking=non_blocking)
            for name, tensor in self._tensor_fields()
        }
        return replace(self, **tensors)

    def create_buffer(self, device: str | torch.device) -> "PackedBatchBuffer":
        """Allocate reusable storage matching this batch's tensor shapes and dtypes."""
        return PackedBatchBuffer(
            {
                name: torch.empty_like(tensor, device=device)
                for name, tensor in self._tensor_fields()
            }
        )


@dataclass(frozen=True)
class PackedBatchBuffer:
    """Reuse tensor storage while keeping source counts and offsets local to each batch."""

    tensors: dict[str, torch.Tensor]

    def copy_from(self, batch: PackedBatch) -> PackedBatch:
        """Return a batch backed by this buffer until the next copy."""
        for name, destination in self.tensors.items():
            source = getattr(batch, name)
            # copy_ otherwise permits broadcasting and silent dtype conversions.
            if source.shape != destination.shape or source.dtype != destination.dtype:
                raise ValueError(
                    f"{name} must match the buffer shape {tuple(destination.shape)} "
                    f"and dtype {destination.dtype}"
                )
            destination.copy_(source, non_blocking=True)
        return replace(batch, **self.tensors)


def build_next_token_batch(
    samples_by_source: Mapping[str, Sequence[Sequence[int]]],
) -> PackedBatch:
    """Pair each input token with the next token in the same sample.

    [BOS, a, b, EOS] gives inputs [BOS, a, b] and targets [a, b, EOS].
    The batch records how many targets each source contributed, including EOS.
    """
    inputs = []
    targets = []
    positions_in_sample = []
    tokens_by_source = {}
    for source, samples in samples_by_source.items():
        start = len(targets)
        for sample in samples:
            inputs.extend(sample[:-1])
            targets.extend(sample[1:])
            positions_in_sample.extend(range(len(sample) - 1))
        if len(targets) > start:
            tokens_by_source[source] = len(targets) - start

    return PackedBatch(
        input_ids=torch.tensor(inputs, dtype=torch.long),
        target_ids=torch.tensor(targets, dtype=torch.long),
        positions_in_sample=torch.tensor(positions_in_sample, dtype=torch.int32),
        tokens_by_source=tokens_by_source,
    )
