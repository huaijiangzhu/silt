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
from silt.train import train


class TrainingTest(unittest.TestCase):
    """Exercise the training loop on a synthetic snapshot."""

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
            tiny = Path(__file__).resolve().parents[1] / "configs/tiny.json"
            preset = json.loads(tiny.read_text())
            preset["max_training_tokens"] = 657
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
            self.assertEqual(settings["training"], preset)
            self.assertIs(settings["config"]["tie_word_embeddings"], False)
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
