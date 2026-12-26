"""Train a small decoder on selected sources. All run artifacts are local and private."""

import argparse
import math
import os
import time
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from silt.checkpoint import CheckpointManager
from silt.config import PermutationARConfig, TrainingConfig
from silt.data import DocumentDataset, PackedBatch, create_dataloader
from silt.data.documents import (
    keep_probabilities,
    load_source_documents,
    split_documents,
)
from silt.data.permutation import PredictionOrderSampler
from silt.diffusion import denoising_loss
from silt.models import AutoregressiveModel, DiffusionModel, LanguageModel, build_model
from silt.tokenizers import fit_tokenizer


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
    loaders: dict[str, DataLoader[PackedBatch]],
    device: str,
) -> tuple[float, dict[str, float]]:
    """Weight the combined validation loss by token count across sources."""
    model.eval()
    # Keep validation masks and feedback draws fixed across checkpoints.
    rng = torch.Generator().manual_seed(0)
    total, count = 0.0, 0
    by_source = {}
    for source, loader in loaders.items():
        subtotal, size = 0.0, 0
        for batch in loader:
            if isinstance(model, DiffusionModel):
                subtotal += denoising_loss(model, batch, rng).item()
            else:
                subtotal += loss(model, batch.to(device), "sum").item()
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
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.num_threads)
    device = args.device
    if device == "cuda":
        if config.precision != "bf16" or not torch.cuda.is_bf16_supported():
            raise ValueError(
                "CUDA varlen training requires BF16 support and a bf16 preset"
            )
        torch.cuda.reset_peak_memory_stats()
    elif config.precision != "fp32":
        raise ValueError("Use an fp32 preset for the CPU/MPS reference path")
    rows, version = load_source_documents(
        args.data, source=args.source, version=args.version
    )
    unknown = config.source_weights.keys() - {source for source, _ in rows}
    if unknown:
        raise ValueError(f"Unselected sources in source_weights: {sorted(unknown)}")
    train_texts, val_texts = split_documents(
        [text for _, text in rows],
        validation_fraction=config.validation_fraction,
        rng=torch.Generator().manual_seed(config.seed),
    )
    held_out = set(val_texts)
    validation = defaultdict(list)
    for source, text in rows:
        if text in held_out:
            validation[source].append(text)
    probabilities = None
    if config.frequency_exponent or config.source_weights:
        probabilities = keep_probabilities(
            [row for row in rows if row[1] not in held_out],
            config.frequency_exponent,
            config.source_weights,
        )
    del rows
    counts = {"train": len(train_texts), "val": len(val_texts)}
    tokenizer = fit_tokenizer(config.tokenizer, train_texts)
    train_dataset = DocumentDataset(train_texts, tokenizer, config.model.context_length)
    val_loaders = {
        source: create_dataloader(
            DocumentDataset(texts, tokenizer, config.model.context_length),
            config.tokens_per_batch,
        )
        for source, texts in validation.items()
    }
    del train_texts, val_texts
    batches = repeat_epochs(
        train_dataset,
        config.tokens_per_batch,
        probabilities,
        shuffle_rng=torch.Generator().manual_seed(config.seed + 1),
        sampling_rng=torch.Generator().manual_seed(config.seed + 2),
    )
    model = build_model(config.model, vocab_size=tokenizer.vocab_size).to(device)
    params = sum(p.numel() for p in model.parameters())
    checkpoints = CheckpointManager.create(
        args.out,
        config,
        tokenizer,
        metadata={
            "version": version,
            "documents": counts,
            "params": params,
            "args": vars(args),
        },
    )
    print(device, params, "parameters", counts, flush=True)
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
    sampler = None
    if isinstance(config.model, PermutationARConfig) and config.model.num_orders > 1:
        sampler = PredictionOrderSampler(
            config.model.context_length,
            config.model.num_orders,
            rng=torch.Generator().manual_seed(config.seed + 4),
        )
    best = float("inf")
    tokens_seen = 0
    next_eval = config.eval_interval_tokens
    start = interval_start = time.monotonic()
    total = torch.zeros((), device=device)
    count = 0
    for step, batch in enumerate(batches, 1):
        if sampler is not None:
            batch = sampler.permute_batch(batch)
        n = batch.target_ids.numel()
        tokens_seen += n
        lr = learning_rate(config, tokens_seen)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            if isinstance(model, DiffusionModel):
                objective = denoising_loss(model, batch, noise_rng) / n
            else:
                objective = loss(model, batch.to(device))
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        optimizer.step()

        total += objective.detach() * n
        count += n
        finished = tokens_seen >= config.max_training_tokens
        if tokens_seen >= next_eval or finished:
            train_loss = total.item() / count
            elapsed = time.monotonic() - interval_start
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                val, by_source = evaluate(model, val_loaders, device)
            record = {
                "step": step,
                "tokens_seen": tokens_seen,
                "tokens_per_second": count / elapsed,
                "train_loss": train_loss,
                "val_loss": val,
                "val_loss_by_source": by_source,
                "lr": lr,
                "seconds": time.monotonic() - start,
                "peak_memory_mb": torch.cuda.max_memory_allocated() / 1e6
                if device == "cuda"
                else None,
            }
            if isinstance(model, DiffusionModel):
                record["objective"] = "masked_denoising"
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
        if finished:
            break

    checkpoints.save_model(model, name="last", step=step)
    restored = checkpoints.load_model()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        score, _ = evaluate(restored.to(device), val_loaders, device)
    if not math.isclose(best, score, rel_tol=1e-4):
        raise RuntimeError("Validation loss changed on reload")
    print("Reload verified", score, flush=True)


def repeat_epochs(
    dataset: DocumentDataset,
    tokens_per_batch: int,
    probabilities: torch.Tensor | None,
    *,
    shuffle_rng: torch.Generator,
    sampling_rng: torch.Generator,
) -> Iterator[PackedBatch]:
    """Resample whole documents before packing each training epoch."""
    if not len(dataset):
        raise ValueError("Training requires at least one sample")
    if probabilities is None:
        loader = create_dataloader(dataset, tokens_per_batch, shuffle_rng=shuffle_rng)
        while True:
            yield from loader
    while True:
        subset = dataset.sample_documents(probabilities, sampling_rng)
        yield from create_dataloader(subset, tokens_per_batch, shuffle_rng=shuffle_rng)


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
        help="One or more source names, or 'all' for the entire snapshot (default: weibo)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    train(parser.parse_args())


if __name__ == "__main__":
    main()
