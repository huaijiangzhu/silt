"""Generate from BOS, with no access to training documents."""

import argparse
import json
from pathlib import Path

import torch
from config import LanguageModelConfig
from model import LanguageModel
from safetensors.torch import load_file
from tokenizer import CharacterTokenizer, SpecialToken


@torch.inference_mode()
def sample(run: Path, count: int, temperature: float = 0.85) -> list[str]:
    """Sample independent documents until EOS or the context limit."""
    meta = json.loads((run / "config.json").read_text())
    config = LanguageModelConfig.model_validate(meta["config"])
    tokenizer = CharacterTokenizer(meta["chars"])
    model = LanguageModel(config)
    model.load_state_dict(load_file(run / "best.safetensors"))
    model.eval()
    x = torch.full((count, 1), SpecialToken.BOS, dtype=torch.long)
    for _ in range(config.context_length):
        logits = model(x)[:, -1, :] / temperature
        logits[:, [SpecialToken.PAD, SpecialToken.BOS, SpecialToken.UNK]] = -torch.inf
        nxt = torch.multinomial(logits.softmax(-1), 1)
        nxt[x[:, -1:] == SpecialToken.EOS] = SpecialToken.EOS
        x = torch.cat((x, nxt), dim=1)
        if (nxt == SpecialToken.EOS).all():
            break
    return [tokenizer.decode(row) for row in x.tolist()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.85)
    args = parser.parse_args()
    if args.count < 1 or args.temperature <= 0:
        parser.error("count and temperature must be positive")
    for t in sample(args.run, args.count, args.temperature):
        print(t)
