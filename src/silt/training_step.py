"""Run one optimizer update, eagerly or by replaying a fixed-shape CUDA graph."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps

import torch

from silt.config import TrainingConfig
from silt.data.packing import PackedBatch, PackedBatchBuffer
from silt.objectives import MaskedBlockDenoising, NextTokenPrediction


class TrainingGraph:
    """Own the capture stream, graph and buffers for one training run."""

    def __init__(self, config: TrainingConfig) -> None:
        """Use real training updates to initialize kernels and lazy AdamW state."""
        self.device = torch.device("cuda")
        self.tokens_per_batch = config.tokens_per_batch
        self.batch_buffer: PackedBatchBuffer | None = None
        self.learning_rate_buffer = torch.empty((), device=self.device)
        self.loss_buffer: torch.Tensor | None = None
        self.capture_stream = torch.cuda.Stream(device=self.device)
        self.graph = torch.cuda.CUDAGraph()
        self.warmup_steps_remaining = 3

    def stage_inputs(self, batch: PackedBatch, learning_rate: float) -> PackedBatch:
        """Use the first full batch as the template for all subsequent updates."""
        if batch.num_targets != self.tokens_per_batch:
            raise ValueError("CUDA graph replay requires a full training batch")
        if self.batch_buffer is None:
            self.batch_buffer = batch.create_buffer(self.device)
        self.learning_rate_buffer.fill_(learning_rate)
        return self.batch_buffer.copy_from(batch)


def capture_cuda_graph(
    update: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor]:
    """Capture the fixed-shape AR update once per TrainingStep instance."""

    @wraps(update)
    def run(
        self: TrainingStep,
        batch: PackedBatch,
        *,
        batch_index: int,
        learning_rate: float,
    ) -> torch.Tensor:
        """Use each batch once, including the warmup and capture batches."""
        state = self.cuda_graph
        if state is None:
            return update(
                self, batch, batch_index=batch_index, learning_rate=learning_rate
            )

        batch = state.stage_inputs(batch, learning_rate)
        if state.warmup_steps_remaining:
            training_stream = torch.cuda.current_stream()
            state.capture_stream.wait_stream(training_stream)
            with torch.cuda.stream(state.capture_stream):
                loss = update(
                    self,
                    batch,
                    batch_index=batch_index,
                    learning_rate=state.learning_rate_buffer,
                )
            training_stream.wait_stream(state.capture_stream)
            loss.record_stream(training_stream)
            state.warmup_steps_remaining -= 1
            return loss

        if state.loss_buffer is None:
            # AR uses only device inputs. Its computation is independent of batch_index.
            with torch.cuda.graph(state.graph, stream=state.capture_stream):
                state.loss_buffer = update(
                    self,
                    batch,
                    batch_index=batch_index,
                    learning_rate=state.learning_rate_buffer,
                )
        # Capture records operations. The first replay executes the capture batch.
        state.graph.replay()
        return state.loss_buffer.clone()

    return run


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
        self.cuda_graph = TrainingGraph(config) if config.use_cuda_graph else None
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

    @capture_cuda_graph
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
