"""Generate from BOS or a masked canvas without reading training data."""

import argparse
from pathlib import Path

import torch

from silt.checkpoint import CheckpointManager
from silt.inference.autoregressive import generate_tokens
from silt.inference.masked_diffusion import denoise
from silt.models import MaskedDiffusionModel
from silt.tokenizers import UnicodeBPE


@torch.inference_mode()
def sample(
    run: Path, count: int, temperature: float = 0.85, *, checkpoint: str = "best"
) -> list[str]:
    """Sample independent documents until EOS or the context limit."""
    checkpoints = CheckpointManager(run)
    tokenizer = checkpoints.tokenizer
    model = checkpoints.load_model(checkpoint)
    model.eval()
    if isinstance(model, MaskedDiffusionModel):
        tokens = denoise(model, count, temperature)
    else:
        tokens = generate_tokens(
            model, count, temperature, byte_fallback=isinstance(tokenizer, UnicodeBPE)
        )
    return [tokenizer.decode(row) for row in tokens.tolist()]


def main() -> None:
    """Parse command-line arguments and run the generate command."""
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--checkpoint", choices=["best", "last"], default="best")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
    if args.count < 1 or args.temperature <= 0:
        parser.error("count and temperature must be positive")
    for t in sample(args.run, args.count, args.temperature, checkpoint=args.checkpoint):
        print(t)


if __name__ == "__main__":
    main()
