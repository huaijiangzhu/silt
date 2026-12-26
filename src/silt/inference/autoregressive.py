"""Generate left to right from the beginning-of-sequence token."""

import torch

from silt.inference.utf8 import mask_invalid_utf8
from silt.models import LanguageModel
from silt.tokenizers import SpecialToken


@torch.inference_mode()
def generate_tokens(
    model: LanguageModel, count: int, temperature: float, *, byte_fallback: bool
) -> torch.Tensor:
    """Extend each prefix until EOS or the context limit."""
    input_ids = torch.full((count, 1), SpecialToken.BOS, dtype=torch.long)
    for remaining in range(model.config.context_length, 0, -1):
        logits = model.next_token_logits(input_ids) / temperature
        logits[:, [SpecialToken.PAD, SpecialToken.BOS, SpecialToken.UNK]] = -torch.inf
        if byte_fallback:
            mask_invalid_utf8(logits, input_ids, remaining)
        next_ids = torch.multinomial(logits.softmax(-1), 1)
        next_ids[input_ids[:, -1:] == SpecialToken.EOS] = SpecialToken.EOS
        input_ids = torch.cat((input_ids, next_ids), dim=1)
        if (next_ids == SpecialToken.EOS).all():
            break
    return input_ids
