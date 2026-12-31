"""Check CUDA graph staging and equivalence to ordinary optimizer steps."""

import unittest

import torch

from silt.config import TrainingConfig
from silt.models import LanguageModel
from silt.objectives import NextTokenPrediction
from silt.training_step import TrainingStep
from tests import TINY_CONFIG_PATH, make_test_batch, requires_cuda


class TrainingStepTest(unittest.TestCase):
    """Cover input changes, capture, learning-rate scheduling and replay."""

    @requires_cuda
    def test_independent_captures(self) -> None:
        """Starting a second run must leave the first graph and loss intact."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.use_cuda_graph = True
        config.tokens_per_batch = 32
        config.model.dropout = 0.0
        first, second = [
            TrainingStep(
                NextTokenPrediction(LanguageModel(config.model, vocab_size=264)).cuda(),
                config,
            )
            for _ in range(2)
        ]
        batch = make_test_batch([list(range(33))])
        for index in range(4):
            loss = first(batch, batch_index=index, learning_rate=config.learning_rate)
        self.assertIsNotNone(first.cuda_graph.loss_buffer)
        self.assertIsNone(second.cuda_graph.loss_buffer)
        original = loss.clone()
        for index in range(4):
            second(batch, batch_index=index, learning_rate=config.learning_rate)
        self.assertIsNotNone(second.cuda_graph.loss_buffer)
        self.assertIsNot(first.cuda_graph.graph, second.cuda_graph.graph)
        torch.testing.assert_close(first.cuda_graph.loss_buffer, original)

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
        replay = TrainingStep(captured, config)
        with self.assertRaisesRegex(ValueError, "full training batch"):
            replay(
                make_test_batch([[1, 2]]),
                batch_index=0,
                learning_rate=config.learning_rate,
            )
        self.assertIsNone(replay.cuda_graph.batch_buffer)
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

        self.assertIsNotNone(replay.cuda_graph.loss_buffer)
        torch.testing.assert_close(
            torch.stack(replay_losses), torch.stack(eager_losses)
        )
        for actual, expected in zip(
            captured.parameters(), eager.parameters(), strict=True
        ):
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(actual.grad, expected.grad)
            torch.testing.assert_close(
                replay.optimizer.state[actual], reference.optimizer.state[expected]
            )
