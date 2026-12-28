"""Split documents into unpadded training samples."""

from collections.abc import Iterable

import torch
from torch.utils.data import Dataset, Subset

from silt.tokenizers import Tokenizer


class DocumentDataset(Dataset[torch.Tensor]):
    """Expose samples of one split without crossing document boundaries."""

    def __init__(
        self,
        documents: Iterable[str],
        tokenizer: Tokenizer,
        max_targets_per_sample: int,
    ) -> None:
        """Overlap samples by one token so each target is predicted exactly once."""
        if max_targets_per_sample < 1:
            raise ValueError("max_targets_per_sample must be positive")
        self._samples: list[torch.Tensor] = []
        self.document_ranges: list[range] = []
        for document in documents:
            first = len(self._samples)
            tokens = torch.tensor(tokenizer.encode(document), dtype=torch.long)
            for start in range(0, len(tokens) - 1, max_targets_per_sample):
                self._samples.append(tokens[start : start + max_targets_per_sample + 1])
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
        """Return one conditioning token followed by the prediction targets."""
        return self._samples[index]
