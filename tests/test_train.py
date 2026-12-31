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

from silt.checkpoint import CheckpointManager, initialize_model
from silt.config import CheckpointInitialization, TrainingConfig
from silt.generate import sample
from silt.tokenizers import load_tokenizer
from silt.train import train
from tests import TINY_CONFIG_PATH, requires_cuda, train_test_tokenizer


class TrainingTest(unittest.TestCase):
    """Exercise the training loop on a synthetic snapshot."""

    def test_require_cuda_before_loading_data(self) -> None:
        """Reject missing CUDA or BF16 support before opening the dataset or run."""
        for available, bf16 in ((False, False), (True, False)):
            with (
                self.subTest(available=available, bf16=bf16),
                patch("torch.cuda.is_available", return_value=available),
                patch("torch.cuda.is_bf16_supported", return_value=bf16),
                self.assertRaisesRegex(RuntimeError, "CUDA"),
            ):
                train(argparse.Namespace(config=TINY_CONFIG_PATH))

    def test_reject_small_heads_before_training(self) -> None:
        """Fail before loading data or compiling an unsupported CUDA kernel."""
        preset = json.loads(TINY_CONFIG_PATH.read_text())
        preset["model"].update(n_head=4, n_embd=32)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "small_heads.json"
            path.write_text(json.dumps(preset))
            with self.assertRaisesRegex(ValueError, "16 channels per head"):
                train(argparse.Namespace(config=path))

    @requires_cuda
    def test_checkpoint_starts_a_new_schedule(self) -> None:
        """A one-step schedule ending at zero LR should preserve the selected weights."""
        root = Path(self.enterContext(TemporaryDirectory()))
        data = root / "data.lance"
        lance.write_dataset(
            pa.table(
                {
                    "source": ["test"] * 4,
                    "source_split": pa.nulls(4, pa.string()),
                    "text": ["甲乙", "乙丙", "丙丁", "丁甲"],
                }
            ),
            str(data),
        )
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.tokenizer = Path(train_test_tokenizer(data))
        tokenizer = load_tokenizer(config.tokenizer / "tokenizer.json")
        base = CheckpointManager.create(root / "base", config, tokenizer, {})
        model = initialize_model(config, tokenizer)
        base.save_model(model, name="last", step=1000)

        config.initialization = CheckpointInitialization(
            run=base.run, checkpoint="last"
        )
        config.tokenizer = base.run
        config.prefetch_depth = 0
        config.warmup_tokens = 0
        config.min_learning_rate = 0
        config.max_training_tokens = config.tokens_per_batch
        config_path = root / "train.json"
        config_path.write_text(config.model_dump_json())
        run = root / "new"
        with redirect_stdout(io.StringIO()):
            train(
                argparse.Namespace(
                    config=config_path,
                    data=str(data),
                    version=1,
                    source=["test"],
                    out=run,
                )
            )
        record = json.loads((run / "metrics.jsonl").read_text())
        self.assertEqual(record["step"], 1)
        self.assertEqual(record["tokens_seen"], config.tokens_per_batch)
        self.assertEqual(record["lr"], 0)
        restored = CheckpointManager(run).load_model()
        torch.testing.assert_close(
            restored.state_dict(), model.state_dict(), rtol=0, atol=0
        )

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
                        "source_split": pa.nulls(60, pa.string()),
                        "text": [t for i in range(30) for t in (f"{i:02}", f"{i:02}")],
                    }
                ),
                str(path),
            )
            preset = json.loads(TINY_CONFIG_PATH.read_text())
            preset["token_mixture"] = {"unselected": 0.5}
            preset["use_cuda_graph"] = True
            preset["eval_interval_tokens"] = 336
            preset["max_training_tokens"] = 657
            preset["model"]["context_length"] = 21
            preset["tokens_per_batch"] = 84
            preset["model"]["tie_word_embeddings"] = False
            preset["tokenizer"] = train_test_tokenizer(path)
            config_path = Path(tmp) / "untied.json"
            config_path.write_text(json.dumps(preset))
            args = argparse.Namespace(
                config=config_path,
                data=str(path),
                version=None,
                source=["a", "b"],
                out=run,
            )
            with redirect_stdout(io.StringIO()):
                train(args)
            settings = json.loads((run / "config.json").read_text())
            self.assertEqual(settings, preset)
            metadata = json.loads((run / "metadata.json").read_text())
            self.assertEqual(metadata["training_params"], metadata["params"])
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
            self.assertEqual([m["step"] for m in metrics], [4, 8])
            last = metrics[-1]
            self.assertEqual(last["objective"], "next_token_prediction")
            # Eight full 84-target batches cross the 657-token threshold.
            self.assertEqual(last["tokens_seen"], 672)
            self.assertEqual(last["step"], 8)
            self.assertEqual(sum(last["tokens_by_source"].values()), 672)
            self.assertEqual(set(last["tokens_by_source"]), {"a", "b"})
            self.assertEqual(set(last["val_loss_by_source"]), {"a", "b"})
            self.assertAlmostEqual(
                last["val_loss"], sum(last["val_loss_by_source"].values()) / 2
            )
            self.assertAlmostEqual(last["lr"], 0.0001)
