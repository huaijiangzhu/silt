"""Regression tests for training, configuration and checkpoints."""

import itertools
import json
import sys
import unittest
from collections import Counter
from collections.abc import Iterator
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
from corpus import keep_probabilities, load_documents, split_documents
from dataloader import Batch, collate_next_token_batch, create_dataloader
from dataset import DocumentDataset
from generate import sample
from model import LanguageModel
from tokenizer import CharacterTokenizer, SpecialToken
from train import loss, repeat_epochs, save_checkpoint


class TrainingTest(unittest.TestCase):
    """Check corpus and decoder behavior on synthetic data."""

    def test_presets(self) -> None:
        """Check presets and reject invalid model and split settings."""
        for name in ("default", "tiny", "width128", "mixed128"):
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

    def test_mixture_settings(self) -> None:
        """Reject weights outside the range for independent document draws."""
        path = Path(__file__).resolve().parents[1] / "training/configs/default.json"
        values = json.loads(path.read_text())
        config = TrainingConfig.model_validate(values)
        self.assertEqual(config.frequency_exponent, 0)
        self.assertEqual(config.source_weights, {})
        for value in (-0.1, 1.1):
            with self.assertRaises(ValidationError):
                TrainingConfig.model_validate({**values, "frequency_exponent": value})
        for value in (0, -1, 1.5, float("nan")):
            with self.assertRaises(ValidationError):
                TrainingConfig.model_validate({**values, "source_weights": {"a": value}})

    def test_mixture_probabilities(self) -> None:
        """Count repeated texts across sources before applying source weights."""
        rows = [("a", "x")] * 3 + [("b", "x"), ("a", "y"), ("b", "z")]
        self.assertEqual(keep_probabilities(rows, 0, {}).tolist(), [1] * 6)
        self.assertEqual(
            keep_probabilities(rows, 0.5, {"a": 0.5}).tolist(),
            [0.25, 0.25, 0.25, 0.5, 0.5, 1],
        )

    def test_document_sampling(self) -> None:
        """Resample every epoch without dropping parts of long documents."""
        docs = ["abcd"] * 24
        dataset = DocumentDataset(docs, CharacterTokenizer.from_documents(docs), 2)
        probabilities = torch.full((len(docs),), 0.5)

        def epochs() -> list[list[int]]:
            """Replay two draws with a dedicated generator."""
            rng = torch.Generator().manual_seed(42)
            return [
                list(dataset.sample_documents(probabilities, rng).indices)
                for _ in range(2)
            ]

        first, second = epochs()
        self.assertEqual(epochs(), [first, second])
        self.assertNotEqual(first, second)
        for indices in (first, second):
            self.assertEqual(len(indices), len(set(indices)))
            counts = Counter(i // 3 for i in indices)
            self.assertEqual(set(counts.values()), {3})
        tiny = torch.full_like(probabilities, 1e-20)
        subset = dataset.sample_documents(tiny, torch.Generator().manual_seed(42))
        self.assertEqual(len(subset), 3)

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

    def test_tokenizer(self) -> None:
        """Preserve checkpoint order and ignore special tokens when decoding."""
        tokenizer = CharacterTokenizer(["乙", "甲"])
        self.assertEqual(tokenizer.vocab_size, 6)
        self.assertEqual(tokenizer.encode("甲乙?"), [1, 5, 4, 3, 2])
        self.assertEqual(tokenizer.decode([1, 5, 4, 3, 2, 4, 0]), "甲乙")
        document = "甲乙🙂"
        tokenizer = CharacterTokenizer.from_documents([document])
        self.assertEqual(tokenizer.decode(tokenizer.encode(document)), document)

    def test_grapheme_tokens(self) -> None:
        """Keep each emoji intact through encoding and checkpoint restoration."""
        units = ["甲", "🤦🏻‍♂️", "❤️", "❄️", "🇵🇸", "👩‍💻", "😉", "😉", "！"]
        document = "".join(units)
        tokenizer = CharacterTokenizer.from_documents([document])
        restored = CharacterTokenizer(tokenizer.chars)
        ids = restored.encode(document)
        self.assertEqual(len(ids), len(units) + 2)
        self.assertEqual([restored.decode([i]) for i in ids[1:-1]], units)
        self.assertEqual(
            restored.encode("🤦🏽‍♂️"),
            [SpecialToken.BOS, SpecialToken.UNK, SpecialToken.EOS],
        )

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

    def test_source_selection(self) -> None:
        """Filter one snapshot without reordering rows or losing duplicates."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.lance"
            lance.write_dataset(
                pa.table(
                    {"source": ["a", "b", "c", "a"], "text": ["x", "y", "z", "x"]}
                ),
                str(path),
            )
            lance.write_dataset(
                pa.table({"source": ["b"], "text": ["w"]}), str(path), mode="append"
            )
            self.assertEqual(
                load_documents(path, source=["b", "a"]), (["x", "y", "x", "w"], 2)
            )
            self.assertEqual(
                load_documents(path, source=["all"], version=1),
                (["x", "y", "z", "x"], 1),
            )
            for invalid in ([], ["a", "all"], ["a", "missing"]):
                with self.assertRaises(ValueError):
                    load_documents(path, source=invalid)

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

    def test_sample_checkpoint_selection(self) -> None:
        """Check the default and final weights can generate independently."""
        config = LanguageModelConfig(
            n_layer=1, n_head=1, n_embd=8, context_length=4, dropout=0, vocab_size=6
        )
        model = LanguageModel(config)
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "config.json").write_text(
                json.dumps({"config": config.model_dump(), "chars": ["a", "b"]})
            )
            save_checkpoint(run / "best.safetensors", model, 1)
            self.assertEqual(len(sample(run, 2)), 2)
            with self.assertRaises(FileNotFoundError):
                sample(run, 2, checkpoint="last")
            save_checkpoint(run / "last.safetensors", model, 2)
            self.assertEqual(len(sample(run, 2, checkpoint="last")), 2)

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
