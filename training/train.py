"""Train a small decoder on selected sources. All run artifacts are local and private."""

import argparse
import json
import math
import os
import time
from collections.abc import Iterator
from pathlib import Path

import torch
from config import LanguageModelConfig, TrainingConfig
from corpus import keep_probabilities, load_source_documents, split_documents
from dataloader import Batch, create_dataloader
from dataset import DocumentDataset
from model import LanguageModel
from safetensors.torch import load_file, save_file
from tokenizer import CharacterTokenizer, SpecialToken
from torch.nn import functional as F
from torch.utils.data import DataLoader


def loss(
    model: LanguageModel, x: torch.Tensor, y: torch.Tensor, reduction: str = "mean"
) -> torch.Tensor:
    """Compute cross-entropy over non-padding targets."""
    # Padding is always on the right, so causal attention shields all real inputs.
    return F.cross_entropy(
        model(x).flatten(0, 1),
        y.reshape(-1),
        ignore_index=SpecialToken.PAD,
        reduction=reduction,
    )


@torch.no_grad()
def evaluate(model: LanguageModel, val_loader: DataLoader[Batch], device: str) -> float:
    """Average validation loss by token across all batches."""
    model.eval()
    total, count = 0.0, 0
    for x, y in val_loader:
        total += loss(model, x.to(device), y.to(device), "sum").item()
        count += (y != SpecialToken.PAD).sum().item()
    return total / count


def load_config(args: argparse.Namespace) -> TrainingConfig:
    """Apply explicit CLI overrides, then validate the complete preset."""
    values = json.loads(args.config.read_text())
    for key in ("steps", "batch_size", "seed"):
        if (value := getattr(args, key)) is not None:
            values[key] = value
    if args.context_length is not None:
        values["model"]["context_length"] = args.context_length
    return TrainingConfig.model_validate(values)


def train(args: argparse.Namespace) -> None:
    """Train on one snapshot and verify the best checkpoint after reloading."""
    config = load_config(args)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.num_threads)
    device = args.device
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
    probabilities = None
    if config.frequency_exponent or config.source_weights:
        held_out = set(val_documents)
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
    val_dataset = DocumentDataset(val_documents, tokenizer, config.model.context_length)
    del documents, train_documents, val_documents
    batches = repeat_epochs(
        train_dataset,
        config.batch_size,
        probabilities,
        shuffle_rng=torch.Generator().manual_seed(config.seed + 1),
        sampling_rng=torch.Generator().manual_seed(config.seed + 2),
    )
    val_loader = create_dataloader(val_dataset, config.batch_size)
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
    warmup = min(config.warmup_steps, max(1, config.steps - 1))
    best = float("inf")
    start = time.monotonic()
    total = torch.zeros((), device=device)
    count = 0
    for step, (x, y) in zip(range(1, config.steps + 1), batches):
        progress = max(0, step - warmup) / max(1, config.steps - warmup)
        lr = (
            config.learning_rate * step / warmup
            if step <= warmup
            else config.min_learning_rate
            + (config.learning_rate - config.min_learning_rate)
            * (1 + math.cos(math.pi * progress))
            / 2
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        objective = loss(model, x.to(device), y.to(device))
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        optimizer.step()

        n = (y != SpecialToken.PAD).sum().item()
        total += objective.detach() * n
        count += n
        if step % config.eval_interval == 0 or step == config.steps:
            val = evaluate(model, val_loader, device)
            record = {
                "step": step,
                "train": total.item() / count,
                "val": val,
                "lr": lr,
                "seconds": time.monotonic() - start,
            }
            record_eval(run, model, record, best)
            best = min(best, val)
            total.zero_()
            count = 0

    save_checkpoint(run / "last.safetensors", model, config.steps)
    restored = LanguageModel(model_config)
    restored.load_state_dict(load_file(run / "best.safetensors"))
    score = evaluate(restored.to(device), val_loader, device)
    if not math.isclose(best, score, rel_tol=1e-4):
        raise RuntimeError("Validation loss changed on reload")
    print("Reload verified", score, flush=True)


def repeat_epochs(
    dataset: DocumentDataset,
    batch_size: int,
    probabilities: torch.Tensor | None,
    *,
    shuffle_rng: torch.Generator,
    sampling_rng: torch.Generator,
) -> Iterator[Batch]:
    """Resample whole documents before length bucketing each training epoch."""
    if not len(dataset):
        raise ValueError("Training requires at least one sample")
    if probabilities is None:
        loader = create_dataloader(dataset, batch_size, shuffle_rng=shuffle_rng)
        while True:
            yield from loader
    while True:
        subset = dataset.sample_documents(probabilities, sampling_rng)
        yield from create_dataloader(subset, batch_size, shuffle_rng=shuffle_rng)


def record_eval(
    run: Path, model: LanguageModel, record: dict[str, float], best: float
) -> None:
    """Append metrics and atomically replace the best weights on improvement."""
    line = json.dumps(record, allow_nan=False)
    with (run / "metrics.jsonl").open("a") as log:
        print(line, file=log)
    print(line, flush=True)
    if record["val"] < best:
        save_checkpoint(run / "best.safetensors", model, int(record["step"]))


def save_checkpoint(path: Path, model: LanguageModel, step: int) -> None:
    """Save weights and step number atomically for later sampling."""
    weights = {k: v.cpu().contiguous() for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    save_file(weights, tmp, metadata={"step": str(step)})
    tmp.replace(path)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/documents.lance")
    parser.add_argument("--version", type=int)
    parser.add_argument(
        "--source",
        nargs="+",
        default=["weibo"],
        help="One or more source names, or 'all' for the entire snapshot (default: weibo)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parent / "configs/default.json"
    )
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--context-length", "--block-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    train(parser.parse_args())
