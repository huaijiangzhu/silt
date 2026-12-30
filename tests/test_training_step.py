"""Check CUDA graph staging and equivalence to ordinary optimizer steps."""

import unittest

import torch

from silt.config import TrainingConfig
from silt.models import LanguageModel
from silt.objectives import NextTokenPrediction
from silt.training_step import CUDAGraphTrainingStep, TrainingStep, copy_to_graph_inputs
from tests import TINY_CONFIG_PATH, make_test_batch, requires_cuda


class TrainingStepTest(unittest.TestCase):
    """Cover input changes, capture, learning-rate scheduling and replay."""

    def test_copy_to_graph_inputs(self) -> None:
        """A smaller sample count clears old boundaries without changing any targets."""
        buffers = make_test_batch([[1, 2]] * 4)
        for samples, offsets in [
            ([[1, 3, 2], [1, 4, 2]], [0, 2, 4, 4, 4]),
            ([[1, 4, 5, 6, 2]], [0, 4, 4, 4, 4]),
            ([[1, 2]] * 4, [0, 1, 2, 3, 4]),
        ]:
            batch = make_test_batch(samples)
            copy_to_graph_inputs(batch, buffers)
            self.assertEqual(buffers.sample_offsets.tolist(), offsets)
            torch.testing.assert_close(buffers.input_ids, batch.input_ids)
            torch.testing.assert_close(buffers.target_ids, batch.target_ids)
        with self.assertRaisesRegex(ValueError, "full training batch"):
            copy_to_graph_inputs(make_test_batch([[1, 2]]), buffers)

    @requires_cuda
    def test_replay_matches_eager_training(self) -> None:
        """Vary tokens, sample boundaries and learning rates across real updates."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.model.dropout = 0.0
        config.tokens_per_batch = 32
        torch.manual_seed(42)
        eager = NextTokenPrediction(LanguageModel(config.model, vocab_size=264)).cuda()
        captured = NextTokenPrediction(
            LanguageModel(config.model, vocab_size=264)
        ).cuda()
        captured.load_state_dict(eager.state_dict())
        reference = TrainingStep(eager, config)
        config.use_cuda_graph = True
        step = TrainingStep(captured, config)
        replay = CUDAGraphTrainingStep(step, config.tokens_per_batch)
        eager_losses, replay_losses = [], []
        for index, size in enumerate((4, 8, 16, 1, 32, 2, 8, 4)):
            samples = [
                [(index + i + j) % 256 + 4 for j in range(size + 1)]
                for i in range(32 // size)
            ]
            batch = make_test_batch(samples)
            lr = config.learning_rate / (index + 1)
            eager_losses.append(reference(batch, batch_index=index, learning_rate=lr))
            replay_losses.append(replay(batch, batch_index=index, learning_rate=lr))

        self.assertIsNotNone(replay.captured_loss)
        torch.testing.assert_close(
            torch.stack(replay_losses), torch.stack(eager_losses)
        )
        for actual, expected in zip(
            captured.parameters(), eager.parameters(), strict=True
        ):
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(actual.grad, expected.grad)
            torch.testing.assert_close(
                step.optimizer.state[actual], reference.optimizer.state[expected]
            )
