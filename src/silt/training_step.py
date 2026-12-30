"""Run one optimizer update, eagerly or by replaying a fixed-shape CUDA graph."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps

import torch

from silt.config import TrainingConfig
from silt.data import PackedBatch
from silt.objectives import MaskedBlockDenoising, NextTokenPrediction


class BatchBuffer:
    """Keep the three packed arrays at the same addresses across updates."""

    def __init__(self, tokens_per_batch: int, device: torch.device) -> None:
        """Allocate exactly one entry per target in each array."""
        self.input_ids = torch.empty(tokens_per_batch, dtype=torch.long, device=device)
        self.target_ids = torch.empty_like(self.input_ids)
        self.positions_in_sample = torch.empty(
            tokens_per_batch, dtype=torch.int32, device=device
        )

    def copy_from(self, batch: PackedBatch) -> PackedBatch:
        """Refresh the arrays and return a view valid until the next copy."""
        if batch.num_targets != self.target_ids.numel():
            raise ValueError("CUDA graph replay requires a full training batch")
        self.input_ids.copy_(batch.input_ids, non_blocking=True)
        self.target_ids.copy_(batch.target_ids, non_blocking=True)
        self.positions_in_sample.copy_(batch.positions_in_sample, non_blocking=True)
        return PackedBatch(
            self.input_ids,
            self.target_ids,
            self.positions_in_sample,
            batch.tokens_by_source,
        )


class TrainingGraph:
    """Own the capture stream, graph and buffers for one training run."""

    def __init__(self, config: TrainingConfig) -> None:
        """Use real training updates to initialize kernels and lazy AdamW state."""
        device = torch.device("cuda")
        self.batch_buffer = BatchBuffer(config.tokens_per_batch, device)
        self.learning_rate_buffer = torch.empty((), device=device)
        self.loss_buffer: torch.Tensor | None = None
        self.capture_stream = torch.cuda.Stream(device=device)
        self.graph = torch.cuda.CUDAGraph()
        self.warmup_steps_remaining = 3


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

        batch = state.batch_buffer.copy_from(batch)
        state.learning_rate_buffer.fill_(learning_rate)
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
