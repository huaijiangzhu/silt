"""Read whole documents and adapt iterable group streams to PyTorch."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, IterableDataset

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


@dataclass
class GroupStream(IterableDataset[SourceGroup]):
    """Create a fresh group iterator for each PyTorch DataLoader pass."""

    iter_groups: Callable[[], Iterator[SourceGroup]]

    def __iter__(self) -> Iterator[SourceGroup]:
        """Construct the stream in the process consuming the dataset."""
        return self.iter_groups()
