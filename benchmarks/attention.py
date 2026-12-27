"""Compare padded SDPA and packed attention on identical synthetic samples."""

import argparse
import json
import time

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from silt.config import AutoregressiveConfig
from silt.data import SequencePacking, collate_packed_batch
from silt.models import AutoregressiveModel
from silt.tokenizers import SpecialToken


def run_step(
    model: AutoregressiveModel,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    packing: SequencePacking | None = None,
) -> torch.Tensor:
    """Time the same forward, cross-entropy and backward work on both paths."""
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(inputs, packing=packing)
        objective = F.cross_entropy(
            logits.flatten(0, -2), targets.flatten(), ignore_index=SpecialToken.PAD
        )
    objective.backward()
    return logits.detach()


def check_parity(
    model: AutoregressiveModel, samples: list[torch.Tensor]
) -> dict[str, float]:
    """Check valid logits and every parameter gradient with dropout disabled."""
    device = next(model.parameters()).device
    batch = collate_packed_batch(samples).to(str(device))
    padded = pad_sequence(samples, batch_first=True).to(device)
    targets = padded[:, 1:]
    model.eval()
    reference = run_step(model, padded[:, :-1], targets)[targets != SpecialToken.PAD]
    gradients = [p.grad.clone() for p in model.parameters()]
    packed = run_step(model, batch.input_ids, batch.target_ids, batch.packing)
    atol, rtol = 0.02, 0.05
    torch.testing.assert_close(packed, reference, atol=atol, rtol=rtol)
    packed_loss = F.cross_entropy(packed.float(), batch.target_ids)
    reference_loss = F.cross_entropy(reference.float(), batch.target_ids)
    torch.testing.assert_close(packed_loss, reference_loss, atol=atol, rtol=rtol)
    max_error = 0.0
    for param, reference_grad in zip(model.parameters(), gradients, strict=True):
        torch.testing.assert_close(param.grad, reference_grad, atol=atol, rtol=rtol)
        max_error = max(max_error, (param.grad - reference_grad).abs().max().item())
    return {
        "loss_error": (packed_loss - reference_loss).abs().item(),
        "max_logit_error": (packed - reference).abs().max().item(),
        "max_gradient_error": max_error,
    }


def benchmark(device: str, iterations: int) -> None:
    """Report synchronized step latency and useful tokens/sec without data loading."""
    if (
        device != "cuda"
        or not torch.cuda.is_available()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(
            "The packed attention benchmark requires a CUDA GPU with BF16 support."
        )
    torch.manual_seed(42)
    torch.set_num_threads(4)
    config = AutoregressiveConfig(
        n_layer=4, n_head=4, n_embd=128, context_length=256, dropout=0
    )
    vocab_size = 4096
    model = AutoregressiveModel(config, vocab_size=vocab_size).to(device)
    lengths = torch.randint(16, 33, (84,)).tolist()
    samples = [torch.randint(1, vocab_size, (n + 1,)) for n in lengths]
    print(json.dumps(check_parity(model, samples)))
    packed = collate_packed_batch(samples).to(device)
    padded = pad_sequence(samples, batch_first=True).to(device)
    for name, inputs, targets, packing in [
        ("padded", padded[:, :-1], padded[:, 1:], None),
        ("packed", packed.input_ids, packed.target_ids, packed.packing),
    ]:
        for _ in range(3):
            run_step(model, inputs, targets, packing)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(iterations):
            run_step(model, inputs, targets, packing)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        print(
            json.dumps(
                {
                    "layout": name,
                    "device": device,
                    "ms_per_step": 1000 * elapsed / iterations,
                    "tokens_per_second": iterations * sum(lengths) / elapsed,
                    "peak_memory_mb": torch.cuda.max_memory_allocated() / 1e6,
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("iterations must be positive")
    benchmark(args.device, args.iterations)
