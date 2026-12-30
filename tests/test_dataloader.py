import unittest
from unittest.mock import Mock, call, patch

import torch

from silt.config import TrainingConfig
from silt.data import (
    SampleReader,
    TokenBudgetSampler,
    build_next_token_batch,
)
from silt.data.pipeline import TrainingBatchIterator
from silt.tokenizers import SpecialToken, UnicodeBPE
from tests import TINY_CONFIG_PATH, make_test_batch, make_test_loader


class DataLoaderTest(unittest.TestCase):
    """Check collation, batch order and source selection."""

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

    def test_build_next_token_batch(self) -> None:
        """Pair tokens within each sample and count all targets from each source."""
        samples = [
            [SpecialToken.BOS, 4, 5, SpecialToken.EOS],
            [SpecialToken.BOS, 6, SpecialToken.EOS],
        ]
        batch = build_next_token_batch({"a": samples[:1], "b": samples[1:]})
        self.assertEqual(batch.tokens_by_source, {"a": 3, "b": 2})
        self.assertEqual(batch.input_ids.tolist(), [1, 4, 5, 1, 6])
        self.assertEqual(batch.target_ids.tolist(), [4, 5, 2, 6, 2])
        self.assertEqual(batch.sample_offsets.tolist(), [0, 3, 5])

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

    def test_exhausted_source(self) -> None:
        """An exact read must fail even if there are some targets left."""
        reader = SampleReader([[1, 4, 2]], max_targets_per_sample=2)
        with self.assertRaisesRegex(ValueError, "exhausted"):
            reader.read_samples(3, split_to_fit=True)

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

    def test_validation_encodes_on_demand(self) -> None:
        """An exact batch boundary must not request the next validation row."""
        tokenizer = UnicodeBPE(list("abcdef"), [])
        with patch.object(tokenizer, "encode", wraps=tokenizer.encode) as encode:
            reader = SampleReader(
                map(tokenizer.encode, ["abc", "d", "ef"]),
                max_targets_per_sample=2,
            )
            encode.assert_not_called()
            first = reader.read_samples(4, split_to_fit=False)
            self.assertEqual([len(s) - 1 for s in first], [2, 2])
            encode.assert_called_once_with("abc")
            tail = []
            while samples := reader.read_samples(4, split_to_fit=False):
                tail.append(make_test_batch(samples).num_targets)
            self.assertEqual(tail, [4, 1])
            self.assertEqual(
                encode.call_args_list, [call("abc"), call("d"), call("ef")]
            )

    def test_pack_across_documents_and_context_boundaries(self) -> None:
        """The last target of a cut becomes the next segment's first input."""
        docs = [[1, 4, 2], [1, 5, 6, 7, 8, 9, 2]]
        reader = SampleReader(docs, max_targets_per_sample=3)
        batch = build_next_token_batch({"a": reader.read_samples(8, split_to_fit=True)})
        self.assertEqual(batch.input_ids.tolist(), [1, 4, 1, 5, 6, 7, 8, 9])
        self.assertEqual(batch.target_ids.tolist(), [4, 2, 5, 6, 7, 8, 9, 2])
        self.assertEqual(batch.sample_offsets.tolist(), [0, 2, 5, 8])
        self.assertEqual(batch.tokens_by_source, {"a": 8})
        self.assertNotIn(SpecialToken.BOS, batch.target_ids)
        self.assertEqual(batch.target_ids.tolist().count(SpecialToken.EOS), 2)

    def test_split_to_fit(self) -> None:
        """Only split at a requested budget boundary when allowed. Keep every target."""
        docs = [list(range(181)), list(range(101))]
        for split, expected in [(True, [[180, 76], [24]]), (False, [[180], [100]])]:
            reader = SampleReader(docs, max_targets_per_sample=256)
            first = reader.read_samples(256, split_to_fit=split)
            second = reader.read_samples(24 if split else 256, split_to_fit=split)
            self.assertEqual(
                [[len(s) - 1 for s in samples] for samples in (first, second)], expected
            )
            targets = [token for sample in first + second for token in sample[1:]]
            self.assertEqual(targets, [token for doc in docs for token in doc[1:]])
