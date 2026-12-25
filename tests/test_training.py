"""Regression tests for training, configuration and checkpoints."""

import itertools
import sys
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import lance
import pyarrow as pa
import torch
from pydantic import ValidationError
from safetensors.torch import load_file, save_file

# Training scripts import sibling modules directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from config import LanguageModelConfig, TrainingConfig
from corpus import load_documents, split_documents
from dataloader import collate_next_token_batch, create_dataloader
from dataset import DocumentDataset
from model import LanguageModel
from tokenizer import CharacterTokenizer, SpecialToken
from train import loss


class TrainingTest(unittest.TestCase):
    """Check corpus and decoder behavior on synthetic data."""

    def test_presets(self) -> None:
        """Check both presets and reject invalid model and split settings."""
        for name in ("default", "tiny"):
            path = (
                Path(__file__).resolve().parents[1]
                / "training"
                / "configs"
                / f"{name}.json"
            )
            config = TrainingConfig.model_validate_json(path.read_text())
            values = config.model_dump()
            with self.assertRaises(ValidationError):
                TrainingConfig.model_validate({**values, "validation_fraction": 1})
            values["model"]["n_head"] = 3
            with self.assertRaises(ValidationError):
                TrainingConfig.model_validate(values)

    def test_tokenizer(self) -> None:
        """Preserve checkpoint order and ignore special tokens when decoding."""
        tokenizer = CharacterTokenizer(["乙", "甲"])
        self.assertEqual(tokenizer.vocab_size, 6)
        self.assertEqual(tokenizer.encode("甲乙?"), [1, 5, 4, 3, 2])
        self.assertEqual(tokenizer.decode([1, 5, 4, 3, 2, 4, 0]), "甲乙")
        document = "甲乙🙂"
        tokenizer = CharacterTokenizer.from_documents([document])
        self.assertEqual(tokenizer.decode(tokenizer.encode(document)), document)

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

    def test_document_isolation(self) -> None:
        """Count every transition once without crossing document boundaries."""
        documents = ["abcde", "甲乙", "abcde", "z"]
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.lance"
            lance.write_dataset(
                pa.table(
                    {
                        "source": ["weibo"] * 4 + ["paper"],
                        "text": documents + ["ignored"],
                    }
                ),
                str(p),
            )
            loaded, version = load_documents(p, source="weibo")
        self.assertEqual(loaded, documents)
        self.assertEqual(version, 1)
        train, val = split_documents(
            loaded, validation_fraction=0.05, rng=torch.Generator().manual_seed(42)
        )
        self.assertFalse(set(train) & set(val))
        tokenizer = CharacterTokenizer.from_documents(loaded)
        ids = {c: i for i, c in enumerate(tokenizer.chars, len(SpecialToken))}
        expected = Counter()
        for document in documents:
            seq = [SpecialToken.BOS, *map(ids.get, document), SpecialToken.EOS]
            expected.update(itertools.pairwise(seq))
        actual = Counter()
        for split in (train, val):
            starts = Counter()
            dataset = DocumentDataset(split, tokenizer, context_length=2)
            for x, y in create_dataloader(dataset, 3):
                self.assertLessEqual(x.size(1), 2)
                for a, b in zip(x.tolist(), y.tolist()):
                    if a[0] == SpecialToken.BOS:
                        starts[b[0]] += 1
                    actual.update((u, v) for u, v in zip(a, b) if v != SpecialToken.PAD)
            self.assertIn(starts[ids["a"]], (0, 2))
        self.assertEqual(expected, actual)

    def test_causality_padding_and_checkpoint(self) -> None:
        """Load legacy block_size metadata and verify causal logits and loss."""
        config = LanguageModelConfig.model_validate(
            {
                "n_layer": 2,
                "n_head": 2,
                "n_embd": 16,
                "block_size": 8,
                "dropout": 0.0,
                "vocab_size": 10,
            }
        )
        model = LanguageModel(config)
        x = torch.tensor([[SpecialToken.BOS, 4, 5], [SpecialToken.BOS, 4, 6]])
        y = torch.tensor([[4, 5, SpecialToken.EOS], [4, 6, SpecialToken.EOS]])
        torch.testing.assert_close(model(x)[0, :2], model(x)[1, :2])

        def padded(a: torch.Tensor) -> torch.Tensor:
            """Append two padding positions."""
            return torch.nn.functional.pad(a, (0, 2), value=SpecialToken.PAD)

        torch.testing.assert_close(loss(model, x, y), loss(model, padded(x), padded(y)))
        loss(model, x, y).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.safetensors"
            save_file(model.state_dict(), path)
            clone = LanguageModel(config)
            clone.load_state_dict(load_file(path))
            torch.testing.assert_close(model(x), clone(x))


if __name__ == "__main__":
    unittest.main()
