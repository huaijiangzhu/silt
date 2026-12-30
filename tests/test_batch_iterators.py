"""Exercise the state of individual training and validation passes."""

import unittest
from unittest.mock import Mock, call

from silt.data.batch_iterators import TrainingBatchIterator, ValidationBatchIterator
from silt.data.packing import SampleReader


class BatchIteratorTest(unittest.TestCase):
    """Use in-memory documents to isolate the iteration policies."""

    def test_training_iterator_owns_one_pass(self) -> None:
        """Advance the budget and unfinished document once per successful next call."""
        allocate = Mock(return_value={"a": 2})
        batches = TrainingBatchIterator(
            readers={"a": SampleReader([[1, 4, 5, 6, 2]], max_targets_per_sample=4)},
            sample_token_budget=allocate,
            tokens_per_batch=2,
            training_steps=2,
        )
        allocate.assert_not_called()
        self.assertIs(iter(batches), batches)
        self.assertEqual(next(batches).target_ids.tolist(), [4, 5])
        last = next(batches)
        self.assertEqual(last.input_ids.tolist(), [5, 6])
        self.assertEqual(last.target_ids.tolist(), [6, 2])
        self.assertIsNone(next(batches, None))
        self.assertIsNone(next(batches, None))
        self.assertEqual(allocate.call_args_list, [call(0), call(1)])

    def test_exhausted_sampler_cannot_end_training_early(self) -> None:
        """Only reaching the configured step count signals normal exhaustion."""
        batches = TrainingBatchIterator(
            readers={"a": SampleReader([[1, 4, 2]], max_targets_per_sample=2)},
            sample_token_budget=Mock(side_effect=[{"a": 1}]),
            tokens_per_batch=1,
            training_steps=2,
        )
        self.assertEqual(next(batches).target_ids.tolist(), [4])
        with self.assertRaisesRegex(RuntimeError, "sampler stopped before batch 1"):
            next(batches)

    def test_invalid_budget_fails_before_reading(self) -> None:
        """A malformed sampler cannot partially consume a batch."""
        for allocation, error in [
            ({"a": 1, "missing": 1}, "Unknown training source"),
            ({"a": 3, "b": -1}, "nonnegative integer"),
            ({"a": 1.5, "b": 0.5}, "nonnegative integer"),
            ({"a": True, "b": True}, "nonnegative integer"),
            ({"a": 1}, "expected 2"),
        ]:
            with self.subTest(allocation=allocation):
                readers = {name: Mock(spec=SampleReader) for name in ("a", "b")}
                batches = TrainingBatchIterator(
                    readers=readers,
                    sample_token_budget=Mock(return_value=allocation),
                    tokens_per_batch=2,
                    training_steps=1,
                )
                with self.assertRaisesRegex(ValueError, error):
                    next(batches)
                for reader in readers.values():
                    reader.read_samples.assert_not_called()

    def test_validation_finishes_each_source_before_reading_the_next(self) -> None:
        """Keep the per-source tail, skip empty sources and open later readers lazily."""
        read_last = Mock(return_value=[1, 7, 2])
        readers = {
            "first": SampleReader([[1, 4, 5, 6, 2]], max_targets_per_sample=3),
            "empty": SampleReader([], max_targets_per_sample=3),
            "last": SampleReader(map(read_last, [0]), max_targets_per_sample=3),
        }
        batches = ValidationBatchIterator(readers, tokens_per_batch=3)
        self.assertIs(iter(batches), batches)
        for targets in ([4, 5, 6], [2]):
            source, batch = next(batches)
            self.assertEqual(source, "first")
            self.assertEqual(batch.target_ids.tolist(), targets)
            read_last.assert_not_called()
        source, batch = next(batches)
        self.assertEqual(source, "last")
        self.assertEqual(batch.target_ids.tolist(), [7, 2])
        read_last.assert_called_once_with(0)
        self.assertIsNone(next(batches, None))
        self.assertIsNone(next(batches, None))
