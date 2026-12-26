"""Check training-only ordering without changing causal visibility or sample boundaries."""

import unittest

import torch
from pydantic import ValidationError

from silt.config import PermutationARConfig
from silt.data import collate_packed_batch
from silt.data.permutation import PredictionOrderSampler
from silt.models import AutoregressiveModel
from silt.tokenizers import SpecialToken


class PermutationTest(unittest.TestCase):
    """Check the prediction order against independently shifted sequences."""

    def setUp(self) -> None:
        """Include a full sample, a continuation and a one-target tail."""
        self.samples = [
            torch.tensor([SpecialToken.BOS, 4, 5, 6, 7, 8, 9]),
            torch.tensor([9, 10, 11, SpecialToken.EOS]),
            torch.tensor([12, 13]),
        ]
        self.batch = collate_packed_batch(self.samples)
        self.config = PermutationARConfig(
            num_orders=4, n_layer=1, n_head=2, n_embd=16, context_length=6, dropout=0
        )

    def test_identity(self) -> None:
        """A bank with one order is exactly the ordinary collator."""
        sampler = PredictionOrderSampler(6, 1, rng=torch.Generator().manual_seed(17))
        result = sampler.permute_batch(self.batch)
        torch.testing.assert_close(result.input_ids, self.batch.input_ids)
        torch.testing.assert_close(result.target_ids, self.batch.target_ids)
        torch.testing.assert_close(
            result.packing.position_ids, self.batch.packing.position_ids
        )
        with self.assertRaises(ValidationError):
            PermutationARConfig.model_validate(
                {**self.config.model_dump(), "num_orders": 0}
            )

    def test_order_and_original_positions(self) -> None:
        """Reproduce Appendix 12 and restrict its order to each shorter sample."""
        sampler = PredictionOrderSampler(6, 1, rng=torch.Generator().manual_seed(0))
        sampler.orders[0] = torch.tensor([2, 0, 1, 4, 5, 3])
        batch = sampler.permute_batch(self.batch)
        self.assertEqual(batch.input_ids.tolist(), [1, 6, 4, 5, 8, 9, 9, 2, 10, 12])
        self.assertEqual(batch.target_ids.tolist(), [6, 4, 5, 8, 9, 7, 2, 10, 11, 13])
        self.assertEqual(
            batch.packing.position_ids.tolist(), [0, 3, 1, 2, 5, 6, 0, 3, 1, 0]
        )
        self.assertEqual(batch.packing.cu_seqlens.tolist(), [0, 6, 9, 10])
        self.assertEqual(batch.packing.max_seqlen, 6)
        self.assertEqual(batch.target_ids.tolist().count(SpecialToken.EOS), 1)
        self.assertEqual(
            self.batch.target_ids.tolist(), [4, 5, 6, 7, 8, 9, 10, 11, 2, 13]
        )

    def test_reproducible_sampling(self) -> None:
        """Draw independently per sample without advancing the global RNG."""
        batch = collate_packed_batch(self.samples[:1] * 32)
        before = torch.get_rng_state()
        outputs = []
        for _ in range(2):
            sampler = PredictionOrderSampler(
                6, 16, rng=torch.Generator().manual_seed(21)
            )
            self.assertEqual(sampler.orders[0].tolist(), list(range(6)))
            outputs.append(sampler.permute_batch(batch).target_ids.view(-1, 6))
        torch.testing.assert_close(outputs[0], outputs[1])
        self.assertGreater(outputs[0].unique(dim=0).size(0), 1)
        for row in outputs[0]:
            torch.testing.assert_close(row.sort().values, self.samples[0][1:])
        torch.testing.assert_close(before, torch.get_rng_state())

    def test_causal_in_permuted_order(self) -> None:
        """Neither later inputs nor other samples can affect an earlier prediction."""
        sampler = PredictionOrderSampler(6, 1, rng=torch.Generator().manual_seed(0))
        sampler.orders[0] = torch.tensor([5, 0, 1, 2, 3, 4])
        batch = sampler.permute_batch(self.batch)
        model = AutoregressiveModel(self.config, vocab_size=32).eval()
        logits = model(batch.input_ids, packing=batch.packing)
        changed = batch.input_ids.clone()
        changed[2:6] = 20
        other = model(changed, packing=batch.packing)
        torch.testing.assert_close(other[:2], logits[:2])
        torch.testing.assert_close(other[6:], logits[6:])
        logits.square().sum().backward()
        grad = model.transformer.position_embedding.weight.grad
        self.assertGreater(grad[6].abs().sum().item(), 0)
