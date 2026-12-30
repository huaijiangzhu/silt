"""Exercise ordered document reads and the shared tokenization pool."""

import unittest
from collections.abc import Iterator
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory

import lance
import pyarrow as pa

from silt.config import PredefinedSplitConfig, TrainingConfig
from silt.data.dataloader import load_training_data
from silt.data.parallel_tokenization import TokenizationPool, prefetch_in_order
from silt.tokenizers import UnicodeBPE, save_tokenizer
from tests import TINY_CONFIG_PATH, make_test_loader


class FailingTokenizer(UnicodeBPE):
    """Fail on one known document inside a worker."""

    def encode(self, text: str) -> list[int]:
        """Leave the other source usable after a failed task."""
        if text == "bad":
            raise ValueError("cannot encode fixture")
        return super().encode(text)


class ParallelTokenizationTest(unittest.TestCase):
    """Check bounded submission, reordering, failures and snapshot pinning."""

    def test_order_and_backpressure(self) -> None:
        """Later results can be ready first. Only consumption frees a slot."""
        submitted: list[Future[int]] = []

        def requests() -> Iterator[Future[int]]:
            """Finish the first two requests in reverse order."""
            while True:
                task = Future()
                submitted.append(task)
                if len(submitted) == 2:
                    task.set_result(2)
                    submitted[0].set_result(1)
                yield task

        results = prefetch_in_order(requests(), depth=2)
        self.assertEqual(len(submitted), 0)
        self.assertEqual(next(results), 1)
        self.assertEqual(len(submitted), 3)
        self.assertEqual(next(results), 2)
        self.assertEqual(len(submitted), 4)
        results.close()
        self.assertTrue(all(task.cancelled() for task in submitted[2:]))

    def test_idle_buffer_leaves_worker_available(self) -> None:
        """A stalled source must neither submit more reads nor occupy the only worker."""
        tmp = self.enterContext(TemporaryDirectory())
        snapshot = lance.write_dataset(
            pa.table({"text": list("abcde")}), str(Path(tmp) / "test.lance")
        )
        tokenizer = UnicodeBPE(list("abcde"), [])
        pool = TokenizationPool(
            snapshot, tokenizer, workers=1, documents_per_task=1, depth=2
        )
        self.addCleanup(pool.close)
        draws = []

        def slow_source() -> Iterator[int]:
            """Record every row for which the loader has requested work."""
            while True:
                for row in range(4):
                    draws.append(row)
                    yield row

        cold = pool.encode_documents(slow_source(), source_size=4)
        hot = pool.encode_documents([4] * 12, source_size=1)
        self.assertEqual(next(cold), tokenizer.encode("a"))
        self.assertEqual(list(hot), [tokenizer.encode("e")] * 12)
        self.assertEqual(draws, [0, 1, 2])
        self.assertEqual(next(cold), tokenizer.encode("b"))
        self.assertEqual(draws, [0, 1, 2, 3])

    def test_worker_failure(self) -> None:
        """Surface the worker exception to the consumer and release queued work."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.tokenization_workers = 1
        data = make_test_loader(
            self,
            FailingTokenizer(["a"], []),
            config,
            training={"x": ["bad"]},
            validation={"x": ["a"]},
        )
        with self.assertRaisesRegex(ValueError, "cannot encode fixture"):
            next(iter(data))
        self.assertEqual([b.num_targets for _, b in data.validation_batches()], [2])

    def test_pinned_snapshot_after_delete_and_overwrite(self) -> None:
        """Use logical positions of live rows before source filtering in every worker."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.split = PredefinedSplitConfig(type="predefined")
        config.tokens_per_batch = 4
        config.max_training_tokens = 4
        config.tokenization_workers = 1
        tokenizer = UnicodeBPE(list("abcd"), [])
        with TemporaryDirectory() as tmp:
            config.tokenizer = Path(tmp)
            save_tokenizer(tokenizer, config.tokenizer / "tokenizer.json")
            path = str(Path(tmp) / "test.lance")
            rows = pa.table(
                {
                    "source": ["gone", "x", "y", "x", "x"],
                    "text": ["deleted", "a", "ignored", "b", "c"],
                    "source_split": ["train"] * 4 + ["validation"],
                }
            )
            snapshot = lance.write_dataset(rows, path)
            snapshot.delete("source = 'gone'")
            with load_training_data(
                path, source="x", version=None, config=config
            ) as loader:
                self.assertEqual(loader.splits.training["x"].tolist(), [0, 2])
                self.assertEqual(loader.splits.validation["x"].tolist(), [3])
                # No worker has opened the snapshot yet.
                lance.write_dataset(
                    rows.set_column(1, "text", pa.array(["d"] * 5)),
                    path,
                    mode="overwrite",
                )
                batch = next(iter(loader))
                self.assertCountEqual(
                    batch.target_ids.tolist(),
                    tokenizer.encode("a")[1:] + tokenizer.encode("b")[1:],
                )
                self.assertEqual(
                    next(loader.validation_batches())[1].target_ids.tolist(),
                    tokenizer.encode("c")[1:],
                )
