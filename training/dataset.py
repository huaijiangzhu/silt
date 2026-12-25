"""Split documents into unpadded training samples."""

from collections.abc import Iterable

import torch
from tokenizer import CharacterTokenizer
from torch.utils.data import Dataset


class DocumentDataset(Dataset[torch.Tensor]):
    """Expose samples of one split without crossing document boundaries."""

    def __init__(
        self,
        documents: Iterable[str],
        tokenizer: CharacterTokenizer,
        context_length: int,
    ) -> None:
        """Overlap samples by one token so each target is predicted exactly once."""
        if context_length < 1:
            raise ValueError("context_length must be positive")
        self._samples: list[torch.Tensor] = []
        for document in documents:
            tokens = torch.tensor(tokenizer.encode(document), dtype=torch.long)
            for start in range(0, len(tokens) - 1, context_length):
                self._samples.append(tokens[start : start + context_length + 1])

    def __len__(self) -> int:
        """Count all samples, including partial ones."""
        return len(self._samples)

    def __getitem__(self, index: int) -> torch.Tensor:
        """Return up to context_length inputs plus the final target."""
        return self._samples[index]
