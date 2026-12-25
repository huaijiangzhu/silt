"""Generate from BOS, with no access to training documents."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from silt.config import LanguageModelConfig
from silt.models import LanguageModel
from silt.tokenizer import CharacterTokenizer, SpecialToken


@torch.inference_mode()
def sample(
    run: Path, count: int, temperature: float = 0.85, *, checkpoint: str = "best"
) -> list[str]:
    """Sample independent documents until EOS or the context limit."""
    if checkpoint not in ("best", "last"):
        raise ValueError("Choose best or last checkpoint")
    meta = json.loads((run / "config.json").read_text())
    config = LanguageModelConfig.model_validate(meta["config"])
    tokenizer = CharacterTokenizer(meta["chars"])
    model = LanguageModel(config)
    weights = load_file(run / f"{checkpoint}.safetensors")
    # Older checkpoints used short embedding names, originally at the root.
    if "token.weight" in weights:
        weights = {f"transformer.{key}": value for key, value in weights.items()}
    if "transformer.token.weight" in weights:
        weights["transformer.token_embedding.weight"] = weights.pop(
            "transformer.token.weight"
        )
        weights["transformer.position_embedding.weight"] = weights.pop(
            "transformer.pos.weight"
        )
    model.load_state_dict(weights)
    model.eval()
    x = torch.full((count, 1), SpecialToken.BOS, dtype=torch.long)
    for _ in range(config.context_length):
        logits = model.next_token_logits(x) / temperature
        logits[:, [SpecialToken.PAD, SpecialToken.BOS, SpecialToken.UNK]] = -torch.inf
        nxt = torch.multinomial(logits.softmax(-1), 1)
        nxt[x[:, -1:] == SpecialToken.EOS] = SpecialToken.EOS
        x = torch.cat((x, nxt), dim=1)
        if (nxt == SpecialToken.EOS).all():
            break
    return [tokenizer.decode(row) for row in x.tolist()]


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
