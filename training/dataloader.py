"""Group similar lengths and collate next-token prediction batches."""

from collections.abc import Iterator

import torch
from dataset import DocumentDataset
from tokenizer import SpecialToken
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Sampler

type Batch = tuple[torch.Tensor, torch.Tensor]


def get_length_bucket(sequence_length: int) -> int:
    """Group input lengths by the smallest power of two that fits them."""
    return (sequence_length - 1).bit_length()


class LengthBatchSampler(Sampler[list[int]]):
    """Group sample indices by length, optionally reshuffling each epoch."""

    def __init__(
        self, dataset: DocumentDataset, batch_size: int, rng: torch.Generator | None
    ) -> None:
        """Cache the power-of-two length bucket for each input sequence."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.buckets = [get_length_bucket(len(sample) - 1) for sample in dataset]
        self.batch_size = batch_size
        self.rng = rng

    def __len__(self) -> int:
        """Count batches including a partially filled final batch."""
        return (len(self.buckets) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        """Shuffle within buckets and across batches only for training."""
        size = len(self.buckets)
        indices = (
            list(range(size))
            if self.rng is None
            else torch.randperm(size, generator=self.rng).tolist()
        )
        indices.sort(key=self.buckets.__getitem__)
        order = (
            range(len(self))
            if self.rng is None
            else torch.randperm(len(self), generator=self.rng).tolist()
        )
        for batch in order:
            start = batch * self.batch_size
            yield indices[start : start + self.batch_size]


def collate_next_token_batch(samples: list[torch.Tensor]) -> Batch:
    """Right-pad samples and align each input with its next-token target.

    Both tensors have shape (batch_size, sequence_length), where sequence_length
    is the longest sample length minus one. The loss ignores PAD targets.
    """
    padded = pad_sequence(samples, batch_first=True, padding_value=SpecialToken.PAD)
    inputs = padded[:, :-1]
    targets = padded[:, 1:]
    return inputs, targets


def create_dataloader(
    dataset: DocumentDataset,
    batch_size: int,
    *,
    shuffle_rng: torch.Generator | None = None,
) -> DataLoader[Batch]:
    """Pass a shuffle generator for training or omit it for stable validation."""
    return DataLoader(
        dataset,
        batch_sampler=LengthBatchSampler(dataset, batch_size, shuffle_rng),
        collate_fn=collate_next_token_batch,
        # Keep DataLoader's worker seed draws separate from dropout and shuffling.
        generator=torch.Generator(),
    )
