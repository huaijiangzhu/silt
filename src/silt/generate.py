"""Generate from BOS, with no access to training documents."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from silt.bpe import BYTE_START, UnicodeBPE
from silt.config import LanguageModelConfig
from silt.models import LanguageModel
from silt.tokenizer import CharacterTokenizer, SpecialToken


def restore_tokenizer(meta: dict) -> CharacterTokenizer | UnicodeBPE:
    """Load the fitted tokenizer or an older character checkpoint."""
    if "tokenizer" not in meta:
        return CharacterTokenizer(meta["chars"])
    state = meta["tokenizer"]
    if state["type"] == "character":
        return CharacterTokenizer(state["chars"])
    if state["type"] == "unicode_bpe":
        return UnicodeBPE(state["alphabet"], state["merges"])
    raise ValueError("Unknown tokenizer type")


def _continuation_range(tail: list[int]) -> tuple[int, int] | None:
    """Return the legal next byte range for an incomplete UTF-8 scalar."""
    for distance, token in enumerate(reversed(tail), 1):
        lead = token - BYTE_START
        if 0x80 <= lead < 0xC0:
            continue
        if not 0xC2 <= lead <= 0xF4:
            return None
        length = 2 if lead < 0xE0 else 3 if lead < 0xF0 else 4
        if distance >= length:
            return None
        # The second byte rules out overlong sequences, surrogates and
        # scalars above U+10FFFF. Later bytes use the entire continuation range.
        if distance == 1:
            if lead == 0xE0:
                return 0xA0, 0xC0
            if lead == 0xED:
                return 0x80, 0xA0
            if lead == 0xF0:
                return 0x90, 0xC0
            if lead == 0xF4:
                return 0x80, 0x90
        return 0x80, 0xC0
    return None


def mask_invalid_utf8(
    logits: torch.Tensor, input_ids: torch.Tensor, remaining: int
) -> None:
    """Allow only complete UTF-8 characters within the generation budget."""
    # At most three bytes can be pending at a token boundary.
    for row, tail in zip(logits, input_ids[:, -3:].tolist(), strict=True):
        continuation = _continuation_range(tail)
        if continuation is not None:
            low, high = continuation
            row[: BYTE_START + low] = -torch.inf
            row[BYTE_START + high :] = -torch.inf
        else:
            row[BYTE_START + 0x80 : BYTE_START + 0xC2] = -torch.inf
            limit = {1: 0xC2, 2: 0xE0, 3: 0xF0}.get(remaining, 0xF5)
            row[BYTE_START + limit : BYTE_START + 256] = -torch.inf


@torch.inference_mode()
def sample(
    run: Path, count: int, temperature: float = 0.85, *, checkpoint: str = "best"
) -> list[str]:
    """Sample independent documents until EOS or the context limit."""
    if checkpoint not in ("best", "last"):
        raise ValueError("Choose best or last checkpoint")
    meta = json.loads((run / "config.json").read_text())
    config = LanguageModelConfig.model_validate(meta["config"])
    tokenizer = restore_tokenizer(meta)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Checkpoint vocabulary size mismatch")
    model = LanguageModel(config)
    weights = load_file(run / f"{checkpoint}.safetensors")
    model.load_checkpoint_weights(weights)
    model.eval()
    x = torch.full((count, 1), SpecialToken.BOS, dtype=torch.long)
    for remaining in range(config.context_length, 0, -1):
        logits = model.next_token_logits(x) / temperature
        logits[:, [SpecialToken.PAD, SpecialToken.BOS, SpecialToken.UNK]] = -torch.inf
        if isinstance(tokenizer, UnicodeBPE):
            mask_invalid_utf8(logits, x, remaining)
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
