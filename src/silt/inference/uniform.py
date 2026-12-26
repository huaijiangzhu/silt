"""Reverse uniform token diffusion under the linear noise schedule."""

import torch

from silt.inference.utf8 import mask_invalid_utf8
from silt.models import DiffusionModel
from silt.tokenizers import SpecialToken


def reverse_probabilities(
    clean_probs: torch.Tensor, noisy_ids: torch.Tensor, t: float, s: float
) -> torch.Tensor:
    """Mix q(x_s | x_t, x_0) over predicted clean tokens (D3PM, Eq. 3).

    The forward marginal retains x_0 with probability 1-t and otherwise
    draws from V tokens. The transition from s to t replaces with (t-s)/(1-s).
    """
    if not 0 <= s < t <= 1:
        raise ValueError("Expected 0 <= s < t <= 1")
    if s == 0:
        return clean_probs

    vocab_size = clean_probs.size(-1)
    observed = noisy_ids.unsqueeze(-1)
    # Bayes denominator q(x_t | x_0), evaluated for every possible x_0.
    evidence = torch.full_like(clean_probs, t / vocab_size)
    evidence.scatter_(-1, observed, 1 - t + t / vocab_size)
    weights = clean_probs / evidence
    # Sum over x_0 first, then multiply by q(x_t | x_s).
    prior = (1 - s) * weights + (s / vocab_size) * weights.sum(-1, keepdim=True)
    replace = (t - s) / (1 - s)
    transition = torch.full_like(prior, replace / vocab_size)
    transition.scatter_(-1, observed, 1 - replace + replace / vocab_size)
    return prior * transition


def denoise_uniform_block(
    model: DiffusionModel, canvas: torch.Tensor, start: int, temperature: float
) -> None:
    """Refine the whole suffix in place, keeping previously completed blocks fixed."""
    block = canvas[:, start:]
    count, width = block.shape
    block.random_(model.lm_head.out_features)
    timesteps = torch.zeros_like(canvas, dtype=torch.float32)
    for step in range(width, 0, -1):
        t = step / width
        timesteps[:, start:] = t
        states = model.compute_hidden_states(canvas, timesteps=timesteps)
        logits = model.lm_head(states[:, start:]) / temperature
        logits[
            :, :, [SpecialToken.PAD, SpecialToken.BOS, SpecialToken.UNK]
        ] = -torch.inf
        if step > 1:
            probs = reverse_probabilities(
                logits.softmax(-1), block, t, (step - 1) / width
            )
            block.copy_(torch.multinomial(probs.flatten(0, 1), 1).view(count, width))
        else:
            # Only the clean draw needs valid UTF-8. Intermediate IDs are noise.
            for pos in range(width):
                scores = logits[:, pos]
                mask_invalid_utf8(scores, block[:, :pos], width - pos)
                block[:, pos] = torch.multinomial(scores.softmax(-1), 1).flatten()
