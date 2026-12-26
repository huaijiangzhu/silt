"""Training-only prediction orders for packed causal language modeling."""

import torch

from silt.data.collator import PackedBatch, SequencePacking


class PredictionOrderSampler:
    """Reuse a fixed bank of noisy left-to-right orders, one draw per sample."""

    def __init__(
        self, context_length: int, num_orders: int, *, rng: torch.Generator
    ) -> None:
        """Keep order zero intact and increase the Gaussian noise by one per order."""
        self.rng = rng
        positions = torch.arange(context_length)
        scales = torch.arange(num_orders)[:, None]
        noise = torch.randn(num_orders, context_length, generator=rng)
        self.orders = (positions + scales * noise).argsort(dim=1)

    def permute_batch(self, batch: PackedBatch) -> PackedBatch:
        """Reorder targets within each sample, then shift them to form the inputs."""
        packing = batch.packing
        lengths = packing.cu_seqlens.diff()
        choices = torch.randint(len(self.orders), lengths.shape, generator=self.rng)
        orders = self.orders.index_select(0, choices)
        # Restrict each fixed order to the target positions present in this sample.
        local_indices = orders[orders < lengths[:, None]]
        starts = torch.arange(len(local_indices)) - packing.position_ids
        targets = batch.target_ids[starts + local_indices]

        # Restore the original anchor at every boundary, including continuation
        # samples whose first token comes from the previous context window.
        anchor = packing.position_ids == 0
        inputs = torch.where(anchor, batch.input_ids, targets.roll(1))
        positions = torch.where(anchor, 0, local_indices.roll(1) + 1)
        return PackedBatch(
            inputs,
            targets,
            SequencePacking(positions, packing.cu_seqlens, packing.max_seqlen),
        )
