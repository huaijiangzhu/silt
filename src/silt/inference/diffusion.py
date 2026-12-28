"""Generate by progressively revealing masked tokens."""

import torch

from silt.inference.utf8 import continuation_range, mask_invalid_utf8
from silt.models import DiffusionModel
from silt.tokenizers import SpecialToken


@torch.inference_mode()
def denoise(model: DiffusionModel, count: int, temperature: float) -> torch.Tensor:
    """Append complete blocks until each row emits EOS or reaches the context limit."""
    config = model.config
    width = config.tokens_per_block
    output = torch.full(
        (count, config.context_length), SpecialToken.PAD, dtype=torch.long
    )
    output[:, 0] = SpecialToken.BOS
    active = torch.arange(count)
    # BOS already fills position zero of the first block.
    start = 1
    for end in range(width, config.context_length + 1, width):
        canvas = output[active, :end]
        canvas[:, start:] = model.mask_id
        _denoise_suffix(model, canvas, start, temperature)
        # Positions are revealed out of order. Finish this block before
        # deciding which EOS is first in sequence order.
        block = canvas[:, start:]
        eos = block == SpecialToken.EOS
        after_eos = eos.long().cumsum(1) > eos.long()
        output[active, start:end] = block.masked_fill(after_eos, SpecialToken.PAD)
        start = end
        active = active[~eos.any(dim=1)]
        if not len(active):
            break
    return output[:, 1:end]


def _denoise_suffix(
    model: DiffusionModel,
    canvas: torch.Tensor,
    start: int,
    temperature: float,
) -> None:
    """Fill only the masked suffix in place, finishing each UTF-8 scalar."""
    count, length = canvas.shape
    mask_id = model.mask_id
    priority = torch.rand(count, length - start)
    rows = torch.arange(count)
    for _ in range(length - start):
        hidden_states = model.compute_hidden_states(canvas)
        positions = start + priority.argmax(dim=1)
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
        priority[rows, positions - start] = -1
        for row, pos in enumerate(positions.tolist()):
            tail = canvas[row, max(0, pos - 2) : pos + 1].tolist()
            if continuation_range(tail) is not None:
                priority[row, pos + 1 - start] = 2
