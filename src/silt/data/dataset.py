"""Split documents into unpadded training samples."""

from collections.abc import Iterable

import torch
from torch.utils.data import Dataset, Subset

from silt.bpe import UnicodeBPE
from silt.tokenizer import CharacterTokenizer


class DocumentDataset(Dataset[torch.Tensor]):
    """Expose samples of one split without crossing document boundaries."""

    def __init__(
        self,
        documents: Iterable[str],
        tokenizer: CharacterTokenizer | UnicodeBPE,
        context_length: int,
    ) -> None:
        """Overlap samples by one token so each target is predicted exactly once."""
        if context_length < 1:
            raise ValueError("context_length must be positive")
        self._samples: list[torch.Tensor] = []
        self.document_ranges: list[range] = []
        for document in documents:
            first = len(self._samples)
            tokens = torch.tensor(tokenizer.encode(document), dtype=torch.long)
            for start in range(0, len(tokens) - 1, context_length):
                self._samples.append(tokens[start : start + context_length + 1])
            self.document_ranges.append(range(first, len(self._samples)))

    def sample_documents(
        self, probabilities: torch.Tensor, rng: torch.Generator
    ) -> Subset[torch.Tensor]:
        """Draw whole documents without replacement, keeping all their samples."""
        if probabilities.shape != (len(self.document_ranges),):
            raise ValueError("Expected one keep probability per document")
        selected = torch.bernoulli(probabilities, generator=rng).nonzero().flatten()
        if not selected.numel():
            # Keep tiny datasets usable even when every draw was rejected.
            selected = torch.multinomial(probabilities, 1, generator=rng)
        indices = [i for doc in selected.tolist() for i in self.document_ranges[doc]]
        return Subset(self, indices)

    def __len__(self) -> int:
        """Count all samples, including partial ones."""
        return len(self._samples)

    def __getitem__(self, index: int) -> torch.Tensor:
        """Return up to context_length inputs plus the final target."""
        return self._samples[index]
