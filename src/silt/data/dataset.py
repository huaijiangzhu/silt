"""Encode each document once, keeping its boundaries intact across epochs."""

from collections.abc import Iterable

import torch
from torch.utils.data import Dataset

from silt.tokenizers import Tokenizer


class DocumentDataset(Dataset[torch.Tensor]):
    """Store one token sequence per document, including BOS and EOS."""

    def __init__(self, documents: Iterable[str], tokenizer: Tokenizer) -> None:
        """Preserve source order and duplicate documents."""
        self._documents = [
            torch.tensor(tokenizer.encode(text), dtype=torch.long) for text in documents
        ]

    def __len__(self) -> int:
        """Count documents before sampling or splitting."""
        return len(self._documents)

    def __getitem__(self, index: int) -> torch.Tensor:
        """Return the cached tokens of one complete document."""
        return self._documents[index]
