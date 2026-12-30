"""Run one optimizer update, eagerly or by replaying a fixed-shape CUDA graph."""

import torch

from silt.config import TrainingConfig
from silt.data import PackedBatch
from silt.objectives import MaskedBlockDenoising, NextTokenPrediction


class TrainingStep:
    """Apply the same normalized loss, gradient clipping and AdamW update in either mode."""

    def __init__(
        self,
        objective: NextTokenPrediction | MaskedBlockDenoising,
        config: TrainingConfig,
    ) -> None:
        """Optimize all objective parameters, decaying only matrices and embeddings."""
        self.objective = objective
        self.max_grad_norm = config.max_grad_norm
        self.optimizer = torch.optim.AdamW(
            [
                {
                    "params": [p for p in objective.parameters() if p.ndim >= 2],
                    "weight_decay": config.weight_decay,
                },
                {
                    "params": [p for p in objective.parameters() if p.ndim < 2],
                    "weight_decay": 0.0,
                },
            ],
            lr=config.learning_rate,
            betas=config.betas,
            fused=True,
            capturable=config.use_cuda_graph,
        )

    def __call__(
        self,
        batch: PackedBatch,
        *,
        batch_index: int,
        learning_rate: float | torch.Tensor,
    ) -> torch.Tensor:
        """Return the detached mean loss for the update just performed."""
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = self.objective(batch, batch_index=batch_index) / batch.num_targets
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.objective.parameters(), self.max_grad_norm)
        self.optimizer.step()
        return loss.detach()


def copy_to_graph_inputs(batch: PackedBatch, buffers: PackedBatch) -> None:
    """Refresh the fixed-size token and boundary arrays used by the graph."""
    if batch.num_targets != buffers.num_targets:
        raise ValueError("CUDA graph replay requires a full training batch")
    buffers.input_ids.copy_(batch.input_ids, non_blocking=True)
    buffers.target_ids.copy_(batch.target_ids, non_blocking=True)
    # Repeated end offsets have zero length. Clear stale boundaries when
    # the new batch contains fewer samples, without padding any tokens.
    count = batch.sample_offsets.numel()
    buffers.sample_offsets[:count].copy_(batch.sample_offsets, non_blocking=True)
    buffers.sample_offsets[count:].fill_(batch.num_targets)


class CUDAGraphTrainingStep:
    """Stage fresh AR inputs and replay the complete update at stable GPU addresses."""

    def __init__(self, step: TrainingStep, tokens_per_batch: int) -> None:
        """Reserve space for up to one sample per target, plus the final boundary."""
        self.step = step
        self.inputs = PackedBatch(
            input_ids=torch.empty(tokens_per_batch, dtype=torch.long, device="cuda"),
            target_ids=torch.empty(tokens_per_batch, dtype=torch.long, device="cuda"),
            sample_offsets=torch.empty(
                tokens_per_batch + 1, dtype=torch.long, device="cuda"
            ),
        )
        self.learning_rate = torch.empty((), device="cuda")
        self.stream = torch.cuda.Stream()
        self.graph = torch.cuda.CUDAGraph()
        self.captured_loss: torch.Tensor | None = None
        # The first real updates initialize kernels and lazy optimizer state.
        self.warmup_steps_remaining = 3

    def __call__(
        self, batch: PackedBatch, *, batch_index: int, learning_rate: float
    ) -> torch.Tensor:
        """Use each batch once, including the warmup and capture batches."""
        copy_to_graph_inputs(batch, self.inputs)
        self.learning_rate.fill_(learning_rate)

        if self.warmup_steps_remaining:
            caller = torch.cuda.current_stream()
            self.stream.wait_stream(caller)
            with torch.cuda.stream(self.stream):
                loss = self.step(
                    self.inputs,
                    batch_index=batch_index,
                    learning_rate=self.learning_rate,
                )
            caller.wait_stream(self.stream)
            loss.record_stream(caller)
            self.warmup_steps_remaining -= 1
            return loss

        if self.captured_loss is None:
            # Only AR can be captured. Its computation is independent of batch_index.
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.captured_loss = self.step(
                    self.inputs,
                    batch_index=batch_index,
                    learning_rate=self.learning_rate,
                )
        # Capture records operations. The first replay executes the capture batch.
        self.graph.replay()
        return self.captured_loss.clone()
