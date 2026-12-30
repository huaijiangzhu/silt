"""Train a small decoder on selected sources. All run artifacts are local and private."""

import argparse
import math
import os
import time
from collections import Counter
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import torch

from silt.checkpoint import CheckpointManager
from silt.config import MaskedBlockDenoisingConfig, TrainingConfig
from silt.data.dataloader import DataLoader, load_training_data
from silt.models import LanguageModel
from silt.objectives import MaskedBlockDenoising, NextTokenPrediction


@torch.no_grad()
def evaluate(
    model: LanguageModel,
    loader: DataLoader,
) -> tuple[float, dict[str, float]]:
    """Return token-weighted autoregressive NLL overall and per source."""
    score = NextTokenPrediction(model).eval()
    total, count = 0.0, 0
    by_source = {}
    for source, batches in groupby(loader.validation_batches(), key=itemgetter(0)):
        subtotal = torch.zeros((), device="cuda", dtype=torch.float64)
        size = 0
        for _, batch in batches:
            subtotal += score(batch)
            size += batch.num_targets
        source_loss = subtotal.item()
        by_source[source] = source_loss / size
        total += source_loss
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
    torch.manual_seed(config.seeds.model)
    torch.set_num_threads(config.num_threads)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Packed training requires a CUDA GPU with BF16 support.")
    if config.precision != "bf16":
        raise ValueError("Packed training requires a bf16 preset.")
    torch.cuda.reset_peak_memory_stats()
    with load_training_data(
        args.data, source=args.source, version=args.version, config=config
    ) as loader:
        train_model(args, loader)


def train_model(args: argparse.Namespace, loader: DataLoader) -> None:
    """Train, validate and verify the best weights using one shared loader."""
    config = loader.config
    tokenizer = loader.tokenizer
    model = LanguageModel(config.model, vocab_size=tokenizer.vocab_size)
    objective = (
        MaskedBlockDenoising(model, config.objective)
        if isinstance(config.objective, MaskedBlockDenoisingConfig)
        else NextTokenPrediction(model)
    ).cuda()
    params = sum(p.numel() for p in model.parameters())
    checkpoints = CheckpointManager.create(
        args.out,
        config,
        tokenizer,
        metadata={
            "version": loader.version,
            "documents": loader.document_counts,
            "params": params,
            "training_params": sum(p.numel() for p in objective.parameters()),
            "args": vars(args),
        },
    )
    print("cuda", params, "parameters", loader.document_counts, flush=True)
    optimizer = torch.optim.AdamW(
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
    )
    best = float("inf")
    tokens_seen = 0
    tokens_by_source: Counter[str] = Counter()
    next_eval = config.eval_interval_tokens
    start = interval_start = time.monotonic()
    total = torch.zeros((), device="cuda")
    count = 0
    for batch_index, batch in enumerate(loader):
        step = batch_index + 1
        n = batch.num_targets
        tokens_seen += n
        tokens_by_source.update(batch.tokens_by_source)
        lr = learning_rate(config, tokens_seen)
        for group in optimizer.param_groups:
            group["lr"] = lr
        objective.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = objective(batch, batch_index=batch_index) / n
        loss.backward()
        torch.nn.utils.clip_grad_norm_(objective.parameters(), config.max_grad_norm)
        optimizer.step()

        total += loss.detach() * n
        count += n
        if tokens_seen >= next_eval or step == config.training_steps:
            train_loss = total.item() / count
            elapsed = time.monotonic() - interval_start
            with torch.autocast("cuda", dtype=torch.bfloat16):
                val, by_source = evaluate(model, loader)
            record = {
                "step": step,
                "objective": config.objective.type,
                "tokens_seen": tokens_seen,
                "tokens_by_source": dict(tokens_by_source),
                "tokens_per_second": count / elapsed,
                "train_loss": train_loss,
                "val_loss": val,
                "val_perplexity": math.exp(val),
                "val_loss_by_source": by_source,
                "lr": lr,
                "seconds": time.monotonic() - start,
                "peak_memory_mb": torch.cuda.max_memory_allocated() / 1e6,
            }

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
        score, _ = evaluate(restored.cuda(), loader)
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
