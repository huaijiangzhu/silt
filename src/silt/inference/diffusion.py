"""Generate by progressively revealing masked tokens."""

import torch

from silt.config import BlockDiffusionConfig
from silt.inference.uniform import denoise_uniform_block
from silt.inference.utf8 import continuation_range, mask_invalid_utf8
from silt.models import DiffusionModel
from silt.tokenizers import SpecialToken


@torch.inference_mode()
def denoise(model: DiffusionModel, count: int, temperature: float) -> torch.Tensor:
    """Sample a single canvas or grow the prefix one block at a time."""
    config = model.config
    if isinstance(config, BlockDiffusionConfig):
        return generate_blocks(model, count, temperature, config)
    canvas = torch.full((count, config.sample_length), model.mask_id, dtype=torch.long)
    _denoise_suffix(
        model,
        canvas,
        0,
        temperature,
        feedback=config.loopholing.feedback == "hidden_states",
    )
    return canvas


def generate_blocks(
    model: DiffusionModel, count: int, temperature: float, config: BlockDiffusionConfig
) -> torch.Tensor:
    """Append complete blocks until each row emits EOS or reaches the context limit."""
    width = config.tokens_per_block
    output = torch.full(
        (count, config.context_length), SpecialToken.PAD, dtype=torch.long
    )
    active = torch.arange(count)
    for start in range(0, config.context_length, width):
        end = start + width
        canvas = output[active, :end]
        if config.noise_type == "uniform":
            denoise_uniform_block(model, canvas, start, temperature)
        else:
            canvas[:, start:] = model.mask_id
            _denoise_suffix(model, canvas, start, temperature, feedback=False)
        # Positions are revealed out of order. Finish this block before
        # deciding which EOS is first in sequence order.
        block = canvas[:, start:]
        eos = block == SpecialToken.EOS
        after_eos = eos.long().cumsum(1) > eos.long()
        output[active, start:end] = block.masked_fill(after_eos, SpecialToken.PAD)
        active = active[~eos.any(dim=1)]
        if not len(active):
            break
    return output[:, :end]


def _denoise_suffix(
    model: DiffusionModel,
    canvas: torch.Tensor,
    start: int,
    temperature: float,
    *,
    feedback: bool,
) -> None:
    """Fill only the masked suffix in place, finishing each UTF-8 scalar."""
    count, length = canvas.shape
    mask_id = model.mask_id
    priority = torch.rand(count, length - start)
    rows = torch.arange(count)
    previous_hidden_states = None
    for _ in range(length - start):
        hidden_states = model.compute_hidden_states(
            canvas, previous_hidden_states=previous_hidden_states
        )
        if feedback:
            previous_hidden_states = hidden_states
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
