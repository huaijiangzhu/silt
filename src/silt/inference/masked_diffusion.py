"""Generate by progressively revealing masked tokens."""

import torch

from silt.inference.utf8 import continuation_range, mask_invalid_utf8
from silt.models import MaskedDiffusionModel
from silt.tokenizers import SpecialToken


@torch.inference_mode()
def denoise(
    model: MaskedDiffusionModel, count: int, temperature: float
) -> torch.Tensor:
    """Reveal one random position per row per step, carrying the last hidden state.

    Finish any UTF-8 byte sequence before picking another position. A lead
    byte must fit before the next visible token or the end of the canvas.
    """
    config = model.config
    length = config.sample_length
    mask_id = model.transformer.mask_id
    canvas = torch.full((count, length), mask_id, dtype=torch.long)
    priority = torch.rand(count, length)
    rows = torch.arange(count)
    previous_hidden_states = None
    for _ in range(length):
        hidden_states = model.transformer(
            canvas, previous_hidden_states=previous_hidden_states
        )
        if config.self_conditioning_probability > 0:
            previous_hidden_states = hidden_states
        positions = priority.argmax(dim=1)
        logits = model.lm_head(hidden_states[rows, positions]) / temperature
        logits[:, [SpecialToken.PAD, SpecialToken.BOS, SpecialToken.UNK]] = -torch.inf
        for row, pos in enumerate(positions.tolist()):
            available = 1
            while available < 4 and pos + available < length:
                if canvas[row, pos + available] != mask_id:
                    break
                available += 1
            mask_invalid_utf8(
                logits[row : row + 1], canvas[row : row + 1, :pos], available
            )
        canvas[rows, positions] = torch.multinomial(logits.softmax(-1), 1).flatten()
        priority[rows, positions] = -1
        for row, pos in enumerate(positions.tolist()):
            tail = canvas[row, max(0, pos - 2) : pos + 1].tolist()
            if continuation_range(tail) is not None:
                priority[row, pos + 1] = 2
    return canvas
