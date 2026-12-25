import sys
import unittest
from collections.abc import Iterator
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from corpus import split_documents
from dataloader import Batch, collate_next_token_batch, create_dataloader
from dataset import DocumentDataset
from tokenizer import CharacterTokenizer, SpecialToken
from train import repeat_epochs


class DataLoaderTest(unittest.TestCase):
    """Check collation, batch order and epoch selection."""

    def test_collate_next_token_batch(self) -> None:
        """Check the shift and padding for two different sample lengths."""
        samples = [
            torch.tensor([SpecialToken.BOS, 4, 5, SpecialToken.EOS]),
            torch.tensor([SpecialToken.BOS, 6, SpecialToken.EOS]),
        ]
        inputs, targets = collate_next_token_batch(samples)
        self.assertEqual(inputs.tolist(), [[1, 4, 5], [1, 6, 2]])
        self.assertEqual(targets.tolist(), [[4, 5, 2], [6, 2, 0]])

    def test_split_and_shuffle(self) -> None:
        """Check holdout size, epoch shuffling and stable validation order."""
        documents = [str(i) for i in range(40)]
        train, val = split_documents(
            documents, validation_fraction=0.05, rng=torch.Generator().manual_seed(42)
        )
        self.assertEqual(len(val), 2)
        tokenizer = CharacterTokenizer.from_documents(documents)
        dataset = DocumentDataset(train, tokenizer, 8)
        val_loader = create_dataloader(DocumentDataset(val, tokenizer, 8), 2)

        def epochs(seed: int) -> list[list[int]]:
            """Collect two passes with the same loader."""
            loader = create_dataloader(
                dataset, 4, shuffle_rng=torch.Generator().manual_seed(seed)
            )
            return [torch.cat([x[:, 1] for x, _ in loader]).tolist() for _ in range(2)]

        first, second = epochs(1)
        self.assertEqual([first, second], epochs(1))
        self.assertNotEqual(first, second)
        self.assertNotEqual(first, epochs(2)[0])
        self.assertEqual(
            [x.tolist() for x, _ in val_loader], [x.tolist() for x, _ in val_loader]
        )

    def test_epoch_selection(self) -> None:
        """Keep baseline batch order and apply selection before bucketing."""
        docs = ["abc", "d", "ef"]
        tokenizer = CharacterTokenizer.from_documents(docs)
        dataset = DocumentDataset(docs, tokenizer, 2)

        def batches(probabilities: torch.Tensor | None) -> Iterator[Batch]:
            """Use the same shuffle seed in both paths."""
            return repeat_epochs(
                dataset,
                2,
                probabilities,
                shuffle_rng=torch.Generator().manual_seed(43),
                sampling_rng=torch.Generator().manual_seed(44),
            )

        baseline = create_dataloader(
            dataset, 2, shuffle_rng=torch.Generator().manual_seed(43)
        )
        actual = batches(None)
        for _ in range(2):
            for expected in baseline:
                torch.testing.assert_close(next(actual), expected)
        selected = batches(torch.tensor([1.0, 0.0, 0.0]))
        expected_inputs, _ = collate_next_token_batch([dataset[0], dataset[1]])
        for _ in range(2):
            inputs, _ = next(selected)
            self.assertCountEqual(inputs.tolist(), expected_inputs.tolist())
