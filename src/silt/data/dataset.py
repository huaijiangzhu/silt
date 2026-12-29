"""Tokenize whole documents on demand."""

from collections.abc import Sequence

import torch
from torch.utils.data import Dataset

from silt.tokenizers import Tokenizer


class DocumentDataset(Dataset[torch.Tensor]):
    """Keep raw texts in source order and encode only the requested rows."""

    def __init__(self, documents: Sequence[str], tokenizer: Tokenizer) -> None:
        """Share the split's texts without copying them or building a token cache."""
        self._documents = documents
        self._tokenizer = tokenizer

    def __len__(self) -> int:
        """Count documents before sampling or splitting."""
        return len(self._documents)

    def __getitem__(self, index: int) -> torch.Tensor:
        """Encode a complete document including BOS and EOS before any cuts."""
        ids = self._tokenizer.encode(self._documents[index])
        return torch.tensor(ids, dtype=torch.long)
