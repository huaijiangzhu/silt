import unittest

import torch

from silt.data import (
    DocumentDataset,
    TokenBatchSampler,
    collate_packed_batch,
    create_dataloader,
)
from silt.data.documents import split_documents
from silt.tokenizers import SpecialToken, UnicodeBPE
from silt.train import repeat_epochs


class DataLoaderTest(unittest.TestCase):
    """Check collation, batch order and epoch selection."""

    def test_collate_packed_batch(self) -> None:
        """Check independent shifts, positions and offsets for two different sample lengths."""
        samples = [
            torch.tensor([SpecialToken.BOS, 4, 5, SpecialToken.EOS]),
            torch.tensor([SpecialToken.BOS, 6, SpecialToken.EOS]),
        ]
        batch = collate_packed_batch(samples)
        self.assertEqual(batch.input_ids.tolist(), [1, 4, 5, 1, 6])
        self.assertEqual(batch.target_ids.tolist(), [4, 5, 2, 6, 2])
        self.assertEqual(batch.packing.position_ids.tolist(), [0, 1, 2, 0, 1])
        self.assertEqual(batch.packing.cu_seqlens.dtype, torch.int32)
        self.assertEqual(batch.packing.cu_seqlens.tolist(), [0, 3, 5])
        self.assertEqual(batch.packing.max_seqlen, 3)

    def test_causal_key_values_share_query_offsets(self) -> None:
        """Ordinary packed causal attention reuses the input projections directly."""
        batch = collate_packed_batch(
            [torch.tensor([1, 4, 2]), torch.tensor([1, 5, 6, 2])]
        )
        key, value = torch.randn(2, 5, 2, 8)
        packed = batch.packing.pack_key_values(key, value)
        self.assertIs(packed.key, key)
        self.assertIs(packed.value, value)
        self.assertIs(packed.offsets, batch.packing.cu_seqlens)
        self.assertEqual(packed.max_length, 3)

    def test_token_sampler(self) -> None:
        """Cover exact boundaries, partial tails and oversize samples."""
        docs = ["ab", "c", "de", "fgh"]
        dataset = DocumentDataset(docs, UnicodeBPE(list("abcdefgh"), []), 4)
        self.assertEqual(list(TokenBatchSampler(dataset, 5)), [[0, 1], [2], [3]])
        with self.assertRaises(ValueError):
            TokenBatchSampler(dataset, 3)

    def test_split_and_shuffle(self) -> None:
        """Check holdout size, epoch shuffling and stable validation order."""
        documents = [str(i) for i in range(40)]
        train, val = split_documents(
            documents, validation_fraction=0.05, rng=torch.Generator().manual_seed(42)
        )
        self.assertEqual(len(val), 2)
        tokenizer = UnicodeBPE(list("0123456789"), [])
        dataset = DocumentDataset(train, tokenizer, 8)
        val_loader = create_dataloader(DocumentDataset(val, tokenizer, 8), 8)

        def epochs(seed: int) -> list[list[int]]:
            """Collect two passes with the same loader."""
            loader = create_dataloader(
                dataset, 4, shuffle_rng=torch.Generator().manual_seed(seed)
            )
            return [torch.cat([b.input_ids for b in loader]).tolist() for _ in range(2)]

        first, second = epochs(1)
        self.assertEqual([first, second], epochs(1))
        self.assertNotEqual(first, second)
        self.assertNotEqual(first, epochs(2)[0])
        self.assertEqual(
            [b.input_ids.tolist() for b in val_loader],
            [b.input_ids.tolist() for b in val_loader],
        )

    def test_epoch_selection(self) -> None:
        """Pack the selected document only, including its final target."""
        docs = ["abc", "d", "ef"]
        tokenizer = UnicodeBPE(list("abcdef"), [])
        dataset = DocumentDataset(docs, tokenizer, 2)
        selected = repeat_epochs(
            dataset,
            4,
            torch.tensor([1.0, 0.0, 0.0]),
            shuffle_rng=torch.Generator().manual_seed(43),
            sampling_rng=torch.Generator().manual_seed(44),
        )
        for _ in range(2):
            batch = next(selected)
            self.assertCountEqual(
                batch.target_ids.tolist(), tokenizer.encode("abc")[1:]
            )
