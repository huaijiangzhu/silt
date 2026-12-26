import argparse
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lance
import pyarrow as pa
import torch
from torch.nn import functional as F

from silt.checkpoint import CheckpointManager
from silt.data.documents import split_documents
from silt.data.permutation import PredictionOrderSampler
from silt.generate import sample
from silt.tokenizers import load_tokenizer
from silt.train import train


class TrainingTest(unittest.TestCase):
    """Exercise the training loop on a synthetic snapshot."""

    def test_token_budget(self) -> None:
        """Finish the batch that crosses the budget and reload the checkpoint."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.lance"
            run = Path(tmp) / "run"
            lance.write_dataset(
                pa.table(
                    {
                        "source": ["a", "b"] * 30,
                        "text": [t for i in range(30) for t in (f"{i:02}", f"{i:02}")],
                    }
                ),
                str(path),
            )
            tiny = Path(__file__).resolve().parents[1] / "configs/tiny.json"
            preset = json.loads(tiny.read_text())
            preset["max_training_tokens"] = 657
            preset["tokens_per_batch"] = 84
            preset["model"]["tie_word_embeddings"] = False
            config_path = Path(tmp) / "untied.json"
            config_path.write_text(json.dumps(preset))
            args = argparse.Namespace(
                config=config_path,
                data=str(path),
                version=None,
                source=["a", "b"],
                out=run,
                device="cpu",
            )
            with redirect_stdout(io.StringIO()):
                train(args)
            settings = json.loads((run / "config.json").read_text())
            self.assertEqual(settings, preset)
            metadata = json.loads((run / "metadata.json").read_text())
            self.assertNotIn("tokenizer", metadata)
            self.assertEqual(metadata["version"], 1)
            self.assertEqual(metadata["documents"], {"train": 58, "val": 2})
            restored = load_tokenizer(run / "tokenizer.json")
            # Each of the 29 training numbers occurs twice and learns one merge.
            self.assertEqual(restored.vocab_size, 4 + 256 + 10 + 29)
            self.assertEqual(restored.decode(restored.encode("新🙂")), "新🙂")
            for name in ("best", "last"):
                self.assertTrue((run / "checkpoints" / f"{name}.safetensors").is_file())
                self.assertEqual(len(sample(run, 2, checkpoint=name)), 2)
            metrics = [
                json.loads(line)
                for line in (run / "metrics.jsonl").read_text().splitlines()
            ]
            last = metrics[-1]
            # Each number plus EOS gives two targets. Five epochs of 84 + 32
            # targets leave 77 more, so the next full batch crosses the budget.
            self.assertEqual(last["tokens_seen"], 664)
            self.assertEqual(last["step"], 11)
            self.assertEqual(set(last["val_loss_by_source"]), {"a", "b"})
            self.assertAlmostEqual(
                last["val_loss"], sum(last["val_loss_by_source"].values()) / 2
            )
            self.assertAlmostEqual(last["lr"], 0.0001)

    def test_permutation_training(self) -> None:
        """Shuffle training only and reproduce validation from natural prefixes."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.lance"
            run = Path(tmp) / "run"
            texts = [f"example number {i}" for i in range(24)]
            lance.write_dataset(
                pa.table({"source": ["a"] * len(texts), "text": texts}), str(path)
            )
            preset = json.loads(
                (Path(__file__).resolve().parents[1] / "configs/tiny.json").read_text()
            )
            preset["model"].update(type="permutation_ar", num_orders=4)
            preset.update(max_training_tokens=256, eval_interval_tokens=128)
            config = Path(tmp) / "permutation.json"
            config.write_text(json.dumps(preset))
            args = argparse.Namespace(
                config=config,
                data=str(path),
                version=1,
                source=["a"],
                out=run,
                device="cpu",
            )
            with (
                patch.object(
                    PredictionOrderSampler,
                    "permute_batch",
                    autospec=True,
                    side_effect=PredictionOrderSampler.permute_batch,
                ) as permute,
                redirect_stdout(io.StringIO()),
            ):
                train(args)

            metrics = list(
                map(json.loads, (run / "metrics.jsonl").read_text().splitlines())
            )
            self.assertEqual(permute.call_count, metrics[-1]["step"])
            store = CheckpointManager(run)
            model = store.load_model("last").eval()
            _, val = split_documents(
                texts,
                validation_fraction=preset["validation_fraction"],
                rng=torch.Generator().manual_seed(preset["seed"]),
            )
            (text,) = val
            tokens = torch.tensor(store.tokenizer.encode(text))
            with torch.no_grad():
                logits = model(tokens[:-1][None])
            expected = F.cross_entropy(logits[0], tokens[1:])
            self.assertAlmostEqual(metrics[-1]["val_loss"], expected.item(), places=5)
            self.assertEqual(len(sample(run, 2)), 2)
