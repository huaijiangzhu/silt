"""Generate left to right from the beginning-of-sequence token."""

import torch

from silt.inference.utf8 import mask_invalid_utf8
from silt.models import LanguageModel
from silt.tokenizers import SpecialToken


def next_token_logits(model: LanguageModel, input_ids: torch.Tensor) -> torch.Tensor:
    """Use causal attention inside each prefix and project only its final position."""
    if input_ids.ndim != 2:
        raise ValueError("Expected a batch of equal-length prefixes")
    positions_in_sample = torch.arange(input_ids.size(1), device=input_ids.device)
    hidden_states = model.transformer(
        model.token_embedding(input_ids),
        positions_in_sample=positions_in_sample,
        attention_mask=positions_in_sample[:, None] >= positions_in_sample[None, :],
    )
    return model.lm_head(hidden_states[:, -1])


@torch.inference_mode()
def generate_tokens(
    model: LanguageModel, count: int, temperature: float
) -> torch.Tensor:
    """Extend each prefix until EOS or the context limit."""
    input_ids = torch.full((count, 1), SpecialToken.BOS, dtype=torch.long)
    for remaining in range(model.config.context_length, 0, -1):
        logits = next_token_logits(model, input_ids) / temperature
        logits[:, [SpecialToken.PAD, SpecialToken.BOS, SpecialToken.UNK]] = -torch.inf
        mask_invalid_utf8(logits, input_ids, remaining)
        next_ids = torch.multinomial(logits.softmax(-1), 1)
        next_ids[input_ids[:, -1:] == SpecialToken.EOS] = SpecialToken.EOS
        input_ids = torch.cat((input_ids, next_ids), dim=1)
        if (next_ids == SpecialToken.EOS).all():
            break
    return input_ids
