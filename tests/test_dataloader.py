import unittest
from unittest.mock import patch

import torch

from silt.config import TrainingConfig
from silt.data import TokenBudgetSampler
from silt.data.batch_iterators import TrainingBatchIterator, ValidationBatchIterator
from silt.tokenizers import UnicodeBPE
from tests import TINY_CONFIG_PATH, make_test_loader


class DataLoaderTest(unittest.TestCase):
    """Check collation, batch order and source selection."""

    def test_synchronous_passes_return_their_own_iterators(self) -> None:
        """Depth zero leaves the training and validation cursors directly accessible."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.prefetch_depth = 0
        loader = make_test_loader(
            self,
            UnicodeBPE(list("ab"), []),
            config,
            training={"x": ["a"]},
            validation={"x": ["b"]},
        )
        self.assertIsInstance(iter(loader), TrainingBatchIterator)
        self.assertIsInstance(loader.validation_batches(), ValidationBatchIterator)

    def test_create_tensors_only_after_packing(self) -> None:
        """The number of token tensors is independent of the document count."""
        tokens = UnicodeBPE(["a"], [])
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.prefetch_depth = 0
        data = make_test_loader(self, tokens, config, training={"a": ["a"]})
        with patch("torch.tensor", wraps=torch.tensor) as create:
            batch = next(iter(data))
        self.assertEqual(batch.num_targets, config.tokens_per_batch)
        self.assertEqual(len(batch.sample_offsets), 1 + config.tokens_per_batch // 2)
        self.assertEqual(create.call_count, 3)

    def test_only_advance_selected_source(self) -> None:
        """One target per batch can alternate between sources inside a document."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.prefetch_depth = 0
        config.tokens_per_batch = 1
        config.max_training_tokens = 16
        texts = {"b": "abcdefghijklmnop", "a": "ponmlkjihgfedcba"}
        tokenizer = UnicodeBPE(list(texts["b"]), [])
        data = make_test_loader(
            self, tokenizer, config, training={k: [v] for k, v in texts.items()}
        )
        sampler = TokenBudgetSampler(
            {"a": 1, "b": 1}, tokens_per_batch=1, seed=config.seeds.source_selection
        )
        encoded = {k: tokenizer.encode(v) for k, v in texts.items()}
        positions = dict.fromkeys(texts, 0)
        with patch.object(tokenizer, "encode", wraps=tokenizer.encode) as encode:
            for i, batch in enumerate(data):
                name = next(k for k, n in sampler.sample(i).items() if n)
                self.assertEqual(batch.tokens_by_source, {name: 1})
                offset = positions[name]
                self.assertEqual(batch.input_ids.item(), encoded[name][offset])
                self.assertEqual(batch.target_ids.item(), encoded[name][offset + 1])
                positions[name] += 1
                self.assertEqual(
                    encode.call_count, sum(n > 0 for n in positions.values())
                )
        self.assertTrue(all(positions.values()))
        self.assertEqual(sum(positions.values()), config.max_training_tokens)

    def test_no_intermediate_context_cut(self) -> None:
        """A 250-target document leaves the next 100-target document intact."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.model.context_length = 256
        config.tokens_per_batch = 512
        config.prefetch_depth = 0
        data = make_test_loader(
            self,
            UnicodeBPE(["x", "y"], []),
            config,
            training={"a": ["x" * 249, "y" * 99]},
        )
        batch = next(iter(data))
        self.assertEqual(sorted(batch.sample_offsets.diff()[:2].tolist()), [100, 250])
        self.assertEqual(batch.num_targets, 512)

    def test_validation_batches(self) -> None:
        """Read each source to completion and keep the partial tail on each pass."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.prefetch_depth = 0
        config.tokens_per_batch = 5
        config.model.context_length = 4
        data = make_test_loader(
            self,
            UnicodeBPE(list("abcdefgh"), []),
            config,
            validation={"test": ["ab", "c", "de", "fgh"]},
        )
        for _ in range(2):
            self.assertEqual(
                [b.num_targets for _, b in data.validation_batches()], [5, 3, 4]
            )

    def test_independent_validation_passes(self) -> None:
        """Even tiny training budgets must leave the validation context intact."""
        tokenizer = UnicodeBPE(list("abcdef"), [])
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.prefetch_depth = 0
        config.tokens_per_batch = 1
        config.model.context_length = 4
        data = make_test_loader(
            self, tokenizer, config, validation={"test": ["abc", "def"]}
        )
        first = data.validation_batches()
        second = data.validation_batches()
        for text in ("abc", "def"):
            expected = tokenizer.encode(text)[1:]
            self.assertEqual(next(first)[1].target_ids.tolist(), expected)
            self.assertEqual(next(second)[1].target_ids.tolist(), expected)
        self.assertIsNone(next(first, None))
        self.assertIsNone(next(second, None))
