"""Train a small decoder on selected sources. All run artifacts are local and private."""

import argparse
import json
import math
import os
import time
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from torch.utils.data import DataLoader

from silt.config import LanguageModelConfig, TrainingConfig
from silt.data import DocumentDataset, PackedBatch, create_dataloader
from silt.data.documents import (
    keep_probabilities,
    load_source_documents,
    split_documents,
)
from silt.models import LanguageModel
from silt.tokenizer import CharacterTokenizer


def loss(
    model: LanguageModel, batch: PackedBatch, reduction: str = "mean"
) -> torch.Tensor:
    """Compute loss on exactly the targets present in this packed batch."""
    logits = model(batch.input_ids, packing=batch.packing)
    return F.cross_entropy(logits, batch.target_ids, reduction=reduction)


@torch.no_grad()
def evaluate(
    model: LanguageModel, loaders: dict[str, DataLoader[PackedBatch]], device: str
) -> tuple[float, dict[str, float]]:
    """Weight the combined validation loss by token count across sources."""
    model.eval()
    total, count = 0.0, 0
    by_source = {}
    for source, loader in loaders.items():
        subtotal, size = 0.0, 0
        for batch in loader:
            subtotal += loss(model, batch.to(device), "sum").item()
            size += batch.target_ids.numel()
        by_source[source] = subtotal / size
        total += subtotal
        count += size
    return total / count, by_source


def learning_rate(config: TrainingConfig, tokens: int) -> float:
    """Warm up linearly and decay by cumulative target count."""
    warmup = min(config.warmup_tokens, config.max_training_tokens)
    if tokens <= warmup and warmup:
        return config.learning_rate * tokens / warmup
    progress = (tokens - warmup) / (config.max_training_tokens - warmup)
    span = config.learning_rate - config.min_learning_rate
    return config.min_learning_rate + span * (1 + math.cos(math.pi * progress)) / 2


def load_config(args: argparse.Namespace) -> TrainingConfig:
    """Apply explicit CLI overrides, then validate the complete preset."""
    values = json.loads(args.config.read_text())
    for key in ("max_training_tokens", "tokens_per_batch", "precision", "seed"):
        if (value := getattr(args, key)) is not None:
            values[key] = value
    for key in ("context_length", "tie_word_embeddings"):
        if (value := getattr(args, key)) is not None:
            values["model"][key] = value
    return TrainingConfig.model_validate(values)


def train(args: argparse.Namespace) -> None:
    """Train on one snapshot and verify the best checkpoint after reloading."""
    config = load_config(args)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.num_threads)
    device = args.device
    if device == "cuda":
        if config.precision != "bf16" or not torch.cuda.is_bf16_supported():
            raise ValueError(
                "CUDA varlen training requires BF16 support and --precision bf16"
            )
        torch.cuda.reset_peak_memory_stats()
    elif config.precision != "fp32":
        raise ValueError("Use --precision fp32 for the CPU/MPS reference path")
    rows, version = load_source_documents(
        args.data, source=args.source, version=args.version
    )
    unknown = config.source_weights.keys() - {source for source, _ in rows}
    if unknown:
        raise ValueError(f"Unselected sources in source_weights: {sorted(unknown)}")
    documents = [text for _, text in rows]
    train_documents, val_documents = split_documents(
        documents,
        validation_fraction=config.validation_fraction,
        rng=torch.Generator().manual_seed(config.seed),
    )
    held_out = set(val_documents)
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
    counts = {"train": len(train_documents), "val": len(val_documents)}
    tokenizer = CharacterTokenizer.from_documents(documents)
    train_dataset = DocumentDataset(
        train_documents, tokenizer, config.model.context_length
    )
    val_loaders = {
        source: create_dataloader(
            DocumentDataset(texts, tokenizer, config.model.context_length),
            config.tokens_per_batch,
        )
        for source, texts in validation.items()
    }
    del documents, train_documents, val_documents
    batches = repeat_epochs(
        train_dataset,
        config.tokens_per_batch,
        probabilities,
        shuffle_rng=torch.Generator().manual_seed(config.seed + 1),
        sampling_rng=torch.Generator().manual_seed(config.seed + 2),
    )
    model_config = LanguageModelConfig(
        **config.model.model_dump(), vocab_size=tokenizer.vocab_size
    )
    model = LanguageModel(model_config).to(device)
    params = sum(p.numel() for p in model.parameters())
    run = args.out
    run.mkdir(parents=True, exist_ok=False)
    metadata = {
        "config": model_config.model_dump(),
        "training": config.model_dump(),
        "chars": tokenizer.chars,
        "version": version,
        "documents": counts,
        "params": params,
        "args": vars(args),
    }
    (run / "config.json").write_text(
        json.dumps(metadata, default=str, ensure_ascii=False)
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
    best = float("inf")
    tokens_seen = 0
    next_eval = config.eval_interval_tokens
    start = interval_start = time.monotonic()
    total = torch.zeros((), device=device)
    count = 0
    for step, batch in enumerate(batches, 1):
        batch = batch.prefix(config.max_training_tokens - tokens_seen).to(device)
        n = batch.target_ids.numel()
        tokens_seen += n
        lr = learning_rate(config, tokens_seen)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            objective = loss(model, batch)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        optimizer.step()

        total += objective.detach() * n
        count += n
        finished = tokens_seen == config.max_training_tokens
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
                "val_perplexity": math.exp(val),
                "val_loss_by_source": by_source,
                "lr": lr,
                "seconds": time.monotonic() - start,
                "peak_memory_mb": torch.cuda.max_memory_allocated() / 1e6
                if device == "cuda"
                else None,
            }
            record_eval(run, model, record, best)
            best = min(best, val)
            total.zero_()
            count = 0
            interval_start = time.monotonic()
            next_eval = (
                tokens_seen // config.eval_interval_tokens + 1
            ) * config.eval_interval_tokens
        if finished:
            break

    save_checkpoint(run / "last.safetensors", model, step)
    restored = LanguageModel(model_config)
    restored.load_checkpoint_weights(load_file(run / "best.safetensors"))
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


def record_eval(run: Path, model: LanguageModel, record: dict, best: float) -> None:
    """Append metrics and atomically replace the best weights on improvement."""
    line = json.dumps(record, allow_nan=False)
    with (run / "metrics.jsonl").open("a") as log:
        print(line, file=log)
    print(line, flush=True)
    if record["val_loss"] < best:
        save_checkpoint(run / "best.safetensors", model, int(record["step"]))


def save_checkpoint(path: Path, model: LanguageModel, step: int) -> None:
    """Save weights and step number atomically for later sampling."""
    state = model.state_dict()
    if model.tie_word_embeddings:
        # Safetensors stores the shared matrix once, under the embedding key.
        del state["lm_head.weight"]
    weights = {k: v.cpu().contiguous() for k, v in state.items()}
    tmp = path.with_suffix(".tmp")
    save_file(weights, tmp, metadata={"step": str(step)})
    tmp.replace(path)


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
    parser.add_argument("--max-training-tokens", type=int)
    parser.add_argument("--precision", choices=["fp32", "bf16"])
    parser.add_argument("--tokens-per-batch", type=int)
    parser.add_argument("--context-length", "--block-size", type=int)
    parser.add_argument("--tie-word-embeddings", action=argparse.BooleanOptionalAction)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    train(parser.parse_args())


if __name__ == "__main__":
    main()
