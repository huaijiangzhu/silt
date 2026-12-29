import unittest
from unittest.mock import call, patch

import torch

from silt.config import TrainingConfig
from silt.data import (
    SampleReader,
    TokenBudgetSampler,
    build_next_token_batch,
    tokenize_documents,
)
from silt.data.pipeline import TrainingData
from silt.data.splits import DocumentSplits
from silt.tokenizers import SpecialToken, UnicodeBPE
from tests import TINY_CONFIG_PATH, make_test_batch


class DataLoaderTest(unittest.TestCase):
    """Check collation, batch order and source selection."""

    def test_build_next_token_batch(self) -> None:
        """Pair tokens within each sample and count all targets from each source."""
        samples = [
            torch.tensor([SpecialToken.BOS, 4, 5, SpecialToken.EOS]),
            torch.tensor([SpecialToken.BOS, 6, SpecialToken.EOS]),
        ]
        batch = build_next_token_batch({"a": samples[:1], "b": samples[1:]})
        self.assertEqual(batch.tokens_by_source, {"a": 3, "b": 2})
        self.assertEqual(batch.input_ids.tolist(), [1, 4, 5, 1, 6])
        self.assertEqual(batch.target_ids.tolist(), [4, 5, 2, 6, 2])
        self.assertEqual(batch.packing.position_ids.tolist(), [0, 1, 2, 0, 1])
        self.assertEqual(batch.packing.sample_offsets.tolist(), [0, 3, 5])

    def test_packed_causality(self) -> None:
        """Restart the causal mask at the start of every sample, including singletons."""
        batch = make_test_batch(
            [torch.tensor([1, 4, 2]), torch.tensor([1, 5, 6, 2]), torch.tensor([1, 2])]
        )
        indices = torch.arange(6)
        allowed = batch.packing.allows_attention(indices[:, None], indices[None, :])
        expected = torch.block_diag(
            *(torch.ones(n, n, dtype=torch.bool).tril() for n in (2, 3, 1))
        )
        torch.testing.assert_close(allowed, expected)

    def test_only_advance_selected_source(self) -> None:
        """One target per batch can alternate between sources inside a document."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.prefetch_depth = 0
        config.tokens_per_batch = 1
        config.max_training_tokens = 16
        texts = {"b": "abcdefghijklmnop", "a": "ponmlkjihgfedcba"}
        tokenizer = UnicodeBPE(list(texts["b"]), [])
        splits = DocumentSplits(
            training={k: [v] for k, v in texts.items()}, validation={}
        )
        data = TrainingData(tokenizer, splits, 1, config)
        sampler = TokenBudgetSampler(
            {"a": 1, "b": 1}, tokens_per_batch=1, seed=config.seeds.source_selection
        )
        encoded = {k: tokenizer.encode(v) for k, v in texts.items()}
        positions = dict.fromkeys(texts, 0)
        with patch.object(tokenizer, "encode", wraps=tokenizer.encode) as encode:
            for i, batch in enumerate(data.training_batches()):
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
        splits = DocumentSplits(training={"a": ["x" * 249, "y" * 99]}, validation={})
        data = TrainingData(UnicodeBPE(["x", "y"], []), splits, 1, config)
        batch = next(data.training_batches())
        self.assertEqual(
            sorted(batch.packing.sample_offsets.diff()[:2].tolist()), [100, 250]
        )
        self.assertEqual(batch.num_targets, 512)

    def test_exhausted_source(self) -> None:
        """An exact read must fail even if there are some targets left."""
        reader = SampleReader([torch.arange(3)], max_targets_per_sample=2)
        with self.assertRaisesRegex(ValueError, "exhausted"):
            reader.read_samples(3, split_to_fit=True)

    def test_validation_batches(self) -> None:
        """Read each source to completion and keep the partial tail on each pass."""
        config = TrainingConfig.model_validate_json(TINY_CONFIG_PATH.read_bytes())
        config.prefetch_depth = 0
        config.tokens_per_batch = 5
        config.model.context_length = 4
        splits = DocumentSplits(
            training={}, validation={"test": ["ab", "c", "de", "fgh"]}
        )
        data = TrainingData(UnicodeBPE(list("abcdefgh"), []), splits, 1, config)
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
        splits = DocumentSplits(training={}, validation={"test": ["abc", "def"]})
        data = TrainingData(tokenizer, splits, 1, config)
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
                tokenize_documents(["abc", "d", "ef"], tokenizer),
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
        docs = [torch.tensor([1, 4, 2]), torch.tensor([1, 5, 6, 7, 8, 9, 2])]
        reader = SampleReader(docs, max_targets_per_sample=3)
        batch = build_next_token_batch({"a": reader.read_samples(8, split_to_fit=True)})
        self.assertEqual(batch.input_ids.tolist(), [1, 4, 1, 5, 6, 7, 8, 9])
        self.assertEqual(batch.target_ids.tolist(), [4, 2, 5, 6, 7, 8, 9, 2])
        self.assertEqual(batch.packing.sample_offsets.tolist(), [0, 2, 5, 8])
        self.assertEqual(batch.packing.position_ids.tolist(), [0, 1, 0, 1, 2, 0, 1, 2])
        self.assertEqual(batch.tokens_by_source, {"a": 8})
        self.assertNotIn(SpecialToken.BOS, batch.target_ids)
        self.assertEqual(batch.target_ids.tolist().count(SpecialToken.EOS), 2)

    def test_split_to_fit(self) -> None:
        """Only split at a requested budget boundary when allowed. Keep every target."""
        docs = [torch.arange(181), torch.arange(101)]
        for split, expected in [(True, [[180, 76], [24]]), (False, [[180], [100]])]:
            reader = SampleReader(docs, max_targets_per_sample=256)
            first = reader.read_samples(256, split_to_fit=split)
            second = reader.read_samples(24 if split else 256, split_to_fit=split)
            self.assertEqual(
                [[len(s) - 1 for s in samples] for samples in (first, second)], expected
            )
            targets = torch.cat([sample[1:] for sample in first + second])
            torch.testing.assert_close(targets, torch.cat([doc[1:] for doc in docs]))
