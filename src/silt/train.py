"""Train a small decoder on selected sources. All run artifacts are local and private."""

import argparse
import math
import os
import time
from collections import Counter
from itertools import islice
from pathlib import Path

import torch
from torch.nn import functional as F

from silt.checkpoint import CheckpointManager
from silt.config import TrainingConfig
from silt.data import PackedBatch, ValidationDataLoader
from silt.data.pipeline import load_training_data
from silt.data.prefetch import prefetch_batches
from silt.diffusion import denoising_loss
from silt.models import AutoregressiveModel, DiffusionModel, LanguageModel, build_model


def loss(
    model: AutoregressiveModel, batch: PackedBatch, reduction: str = "mean"
) -> torch.Tensor:
    """Compute loss on exactly the targets present in this packed batch."""
    if isinstance(model, DiffusionModel):
        raise TypeError("Next-token loss requires causal attention")
    logits = model(batch.input_ids, packing=batch.packing)
    return F.cross_entropy(logits, batch.target_ids, reduction=reduction)


@torch.no_grad()
def evaluate(
    model: LanguageModel,
    loaders: dict[str, ValidationDataLoader],
    *,
    prefetch_depth: int,
) -> tuple[float, dict[str, float]]:
    """Weight the combined validation loss by token count across sources."""
    model.eval()
    # Keep validation masks fixed across checkpoints.
    rng = torch.Generator().manual_seed(0)
    total, count = 0.0, 0
    by_source = {}
    for source, loader in loaders.items():
        subtotal, size = 0.0, 0
        with prefetch_batches(loader, depth=prefetch_depth) as batches:
            for batch in batches:
                if isinstance(model, DiffusionModel):
                    subtotal += denoising_loss(model, batch, rng).item()
                else:
                    subtotal += loss(model, batch.to("cuda"), "sum").item()
                size += batch.target_ids.numel()
        by_source[source] = subtotal / size
        total += subtotal
        count += size
    return total / count, by_source


def learning_rate(config: TrainingConfig, tokens: int) -> float:
    """Warm up linearly and decay by cumulative target count."""
    tokens = min(tokens, config.max_training_tokens)
    warmup = min(config.warmup_tokens, config.max_training_tokens)
    if tokens <= warmup and warmup:
        return config.learning_rate * tokens / warmup
    progress = (tokens - warmup) / (config.max_training_tokens - warmup)
    span = config.learning_rate - config.min_learning_rate
    return config.min_learning_rate + span * (1 + math.cos(math.pi * progress)) / 2


def train(args: argparse.Namespace) -> None:
    """Train on one snapshot and verify the best checkpoint after reloading."""
    config = TrainingConfig.model_validate_json(args.config.read_text())
    if config.model.n_embd // config.model.n_head < 16:
        raise ValueError(
            "CUDA FlexAttention training requires at least 16 channels per head"
        )
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.num_threads)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Packed training requires a CUDA GPU with BF16 support.")
    if config.precision != "bf16":
        raise ValueError("Packed training requires a bf16 preset.")
    torch.cuda.reset_peak_memory_stats()
    data = load_training_data(
        args.data, source=args.source, version=args.version, config=config
    )
    tokenizer = data.tokenizer
    model = build_model(config.model, vocab_size=tokenizer.vocab_size).cuda()
    params = sum(p.numel() for p in model.parameters())
    checkpoints = CheckpointManager.create(
        args.out,
        config,
        tokenizer,
        metadata={
            "version": data.version,
            "documents": data.document_counts,
            "params": params,
            "args": vars(args),
        },
    )
    print("cuda", params, "parameters", data.document_counts, flush=True)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.parameters() if p.ndim >= 2],
                "weight_decay": config.weight_decay,
            },
            {
                "params": [p for p in model.parameters() if p.ndim < 2],
                "weight_decay": 0.0,
            },
        ],
        lr=config.learning_rate,
        betas=config.betas,
    )
    noise_rng = torch.Generator().manual_seed(config.seed + 3)
    best = float("inf")
    tokens_seen = 0
    tokens_by_source: Counter[str] = Counter()
    next_eval = config.eval_interval_tokens
    start = interval_start = time.monotonic()
    total = torch.zeros((), device="cuda")
    count = 0
    training = islice(data.training_batches, config.training_steps)
    with prefetch_batches(training, depth=config.prefetch_depth) as batches:
        for step, batch in enumerate(batches, 1):
            n = batch.target_ids.numel()
            tokens_seen += n
            tokens_by_source.update(batch.tokens_by_source)
            lr = learning_rate(config, tokens_seen)
            for group in optimizer.param_groups:
                group["lr"] = lr
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if isinstance(model, DiffusionModel):
                    objective = denoising_loss(model, batch, noise_rng) / n
                else:
                    objective = loss(model, batch.to("cuda"))
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()

            total += objective.detach() * n
            count += n
            if tokens_seen >= next_eval or step == config.training_steps:
                train_loss = total.item() / count
                elapsed = time.monotonic() - interval_start
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    val, by_source = evaluate(
                        model,
                        data.validation_loaders,
                        prefetch_depth=config.prefetch_depth,
                    )
                record = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "tokens_by_source": dict(tokens_by_source),
                    "tokens_per_second": count / elapsed,
                    "train_loss": train_loss,
                    "val_loss": val,
                    "val_loss_by_source": by_source,
                    "lr": lr,
                    "seconds": time.monotonic() - start,
                    "peak_memory_mb": torch.cuda.max_memory_allocated() / 1e6,
                }
                if isinstance(model, DiffusionModel):
                    record["objective"] = model.config.type
                else:
                    record["val_perplexity"] = math.exp(val)
                checkpoints.log_metrics(record)
                if val < best:
                    checkpoints.save_model(model, name="best", step=step)
                    best = val
                total.zero_()
                count = 0
                interval_start = time.monotonic()
                next_eval = (
                    tokens_seen // config.eval_interval_tokens + 1
                ) * config.eval_interval_tokens

    checkpoints.save_model(model, name="last", step=step)
    restored = checkpoints.load_model()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        score, _ = evaluate(
            restored.cuda(),
            data.validation_loaders,
            prefetch_depth=config.prefetch_depth,
        )
    if not math.isclose(best, score, rel_tol=1e-4):
        raise RuntimeError("Validation loss changed on reload")
    print("Reload verified", score, flush=True)


def main() -> None:
    """Parse command-line arguments and run the train command."""
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="datasets/documents.lance")
    parser.add_argument("--version", type=int)
    parser.add_argument(
        "--source",
        nargs="+",
        default=["weibo"],
        help="One or more training sources, or 'all' for all training sources (default: weibo)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/autoregressive.json")
    )
    train(parser.parse_args())


if __name__ == "__main__":
    main()
