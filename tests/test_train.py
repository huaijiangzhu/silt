import argparse
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import lance
import pyarrow as pa

from silt.generate import sample
from silt.tokenizers import load_tokenizer
from silt.train import train
from tests import requires_cuda


class TrainingTest(unittest.TestCase):
    """Exercise the training loop on a synthetic snapshot."""

    def test_reject_cpu_before_loading_data(self) -> None:
        """Reject unsupported training devices before opening the dataset or run."""
        tiny = Path(__file__).resolve().parents[1] / "configs/tiny.json"
        for device in ("cpu", "mps"):
            with (
                self.subTest(device=device),
                self.assertRaisesRegex(RuntimeError, "CUDA"),
            ):
                train(argparse.Namespace(config=tiny, device=device))

    def test_reject_small_heads_before_training(self) -> None:
        """Fail before loading data or compiling an unsupported CUDA kernel."""
        tiny = Path(__file__).resolve().parents[1] / "configs/tiny.json"
        preset = json.loads(tiny.read_text())
        preset["model"].update(n_head=4, n_embd=32)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "small_heads.json"
            path.write_text(json.dumps(preset))
            with self.assertRaisesRegex(ValueError, "16 channels per head"):
                train(argparse.Namespace(config=path, device="cuda"))

    @requires_cuda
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
                device="cuda",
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
