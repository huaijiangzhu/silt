"""Regression tests for training, configuration and checkpoints."""

import argparse
import io
import itertools
import json
import sys
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import lance
import pyarrow as pa
import torch
from pydantic import ValidationError
from safetensors.torch import load_file, save_file

# Training scripts import sibling modules directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from benchmark import check_parity
from config import LanguageModelConfig, TrainingConfig
from corpus import keep_probabilities, load_documents, split_documents
from dataloader import TokenBatchSampler, collate_packed_batch, create_dataloader
from dataset import DocumentDataset
from generate import sample
from model import LanguageModel
from tokenizer import CharacterTokenizer, SpecialToken
from train import loss, repeat_epochs, save_checkpoint, train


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
                TrainingConfig.model_validate(
                    {**values, "source_weights": {"a": value}}
                )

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
        """Pack the selected document only, including its final target."""
        docs = ["abc", "d", "ef"]
        tokenizer = CharacterTokenizer.from_documents(docs)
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

    def test_token_sampler(self) -> None:
        """Cover exact boundaries, partial tails and oversize samples."""
        docs = ["ab", "c", "de", "fgh"]
        dataset = DocumentDataset(docs, CharacterTokenizer.from_documents(docs), 4)
        self.assertEqual(list(TokenBatchSampler(dataset, 5)), [[0, 1], [2], [3]])
        with self.assertRaises(ValueError):
            TokenBatchSampler(dataset, 3)

    def test_packed_gradients(self) -> None:
        """Compare unequal segments and a single-token tail with padded SDPA."""
        config = LanguageModelConfig(
            n_layer=2, n_head=2, n_embd=64, context_length=8, dropout=0, vocab_size=16
        )
        samples = [torch.tensor(s) for s in ([1, 4, 2], [1, 5, 6, 7, 2], [8, 2])]
        model = LanguageModel(config)
        check_parity(model, samples)
        batch = collate_packed_batch(samples)
        before = model(batch)
        batch.input_ids[0] = 9
        torch.testing.assert_close(before[2:], model(batch)[2:])
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            check_parity(model.cuda(), samples)

    def test_token_budget(self) -> None:
        """Train and reload on two synthetic sources with a partial final batch."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.lance"
            run = Path(tmp) / "run"
            lance.write_dataset(
                pa.table(
                    {
                        "source": ["a", "b"] * 30,
                        "text": [t for i in range(30) for t in (str(i), str(i))],
                    }
                ),
                str(path),
            )
            args = argparse.Namespace(
                config=Path(__file__).resolve().parents[1]
                / "training/configs/tiny.json",
                data=str(path),
                version=None,
                source=["a", "b"],
                out=run,
                device="cpu",
                tokens_per_batch=128,
                max_training_tokens=657,
                precision=None,
                seed=None,
                context_length=None,
            )
            with redirect_stdout(io.StringIO()):
                train(args)
            metrics = [
                json.loads(line)
                for line in (run / "metrics.jsonl").read_text().splitlines()
            ]
            last = metrics[-1]
            self.assertEqual(last["tokens_seen"], 657)
            self.assertEqual(set(last["val_loss_by_source"]), {"a", "b"})
            self.assertAlmostEqual(
                last["val_loss"], sum(last["val_loss_by_source"].values()) / 2
            )
            self.assertAlmostEqual(last["lr"], 0.0001)
            self.assertEqual(len(sample(run, 2, checkpoint="last")), 2)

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

    def test_collate_packed_batch(self) -> None:
        """Check independent shifts, positions and offsets for two different sample lengths."""
        samples = [
            torch.tensor([SpecialToken.BOS, 4, 5, SpecialToken.EOS]),
            torch.tensor([SpecialToken.BOS, 6, SpecialToken.EOS]),
        ]
        batch = collate_packed_batch(samples)
        self.assertEqual(batch.input_ids.tolist(), [1, 4, 5, 1, 6])
        self.assertEqual(batch.target_ids.tolist(), [4, 5, 2, 6, 2])
        self.assertEqual(batch.position_ids.tolist(), [0, 1, 2, 0, 1])
        self.assertEqual(batch.cu_seqlens.dtype, torch.int32)
        self.assertEqual(batch.cu_seqlens.tolist(), [0, 3, 5])
        self.assertEqual(batch.max_seqlen, 3)
        self.assertEqual(batch.prefix(4).cu_seqlens.tolist(), [0, 3, 4])
        self.assertEqual(batch.prefix(3).cu_seqlens.tolist(), [0, 3])
        self.assertEqual(batch.prefix(2).max_seqlen, 2)
        self.assertEqual(batch.prefix(2).target_ids.tolist(), [4, 5])

    def test_split_and_shuffle(self) -> None:
        """Check holdout size, epoch shuffling and stable validation order."""
        documents = [str(i) for i in range(40)]
        train, val = split_documents(
            documents, validation_fraction=0.05, rng=torch.Generator().manual_seed(42)
        )
        self.assertEqual(len(val), 2)
        tokenizer = CharacterTokenizer.from_documents(documents)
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
            for batch in create_dataloader(dataset, 3):
                self.assertLessEqual(batch.max_seqlen, 2)
                self.assertLessEqual(batch.target_ids.numel(), 3)
                for a, b in zip(batch.input_ids.tolist(), batch.target_ids.tolist()):
                    if a == SpecialToken.BOS:
                        starts[b] += 1
                    actual[a, b] += 1
            self.assertIn(starts[ids["a"]], (0, 2))
        self.assertEqual(expected, actual)

    def test_generation_logits(self) -> None:
        """Match dense next-token scores for single and batched growing prefixes."""
        config = LanguageModelConfig(
            n_layer=1, n_head=2, n_embd=16, context_length=4, dropout=0.1, vocab_size=10
        )
        model = LanguageModel(config).eval()
        prefixes = torch.tensor([[1, 4, 5, 6], [1, 7, 8, 9]])
        for size in (1, 2):
            for length in range(1, 5):
                inputs = prefixes[:size, :length]
                torch.testing.assert_close(
                    model.next_token_logits(inputs), model.forward_dense(inputs)[:, -1]
                )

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
        torch.testing.assert_close(
            model.forward_dense(x)[0, :2], model.forward_dense(x)[1, :2]
        )

        batch = collate_packed_batch([torch.cat((a, b[-1:])) for a, b in zip(x, y)])
        torch.testing.assert_close(model(batch), model.forward_dense(x).flatten(0, 1))
        loss(model, batch).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.safetensors"
            save_file(model.state_dict(), path)
            clone = LanguageModel(config)
            clone.load_state_dict(load_file(path))
            torch.testing.assert_close(model.forward_dense(x), clone.forward_dense(x))


if __name__ == "__main__":
    unittest.main()
