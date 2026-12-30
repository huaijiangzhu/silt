"""Compare padded SDPA and packed attention on identical synthetic samples."""

import argparse
import json
import time

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from silt.config import ModelConfig
from silt.data import PackedBatch, build_next_token_batch
from silt.models import LanguageModel
from silt.objectives import NextTokenPrediction
from silt.tokenizers import SpecialToken


def batched_causal_logits(
    model: LanguageModel, input_ids: torch.Tensor
) -> torch.Tensor:
    """Use a triangular SDPA reference independent of the packed objective."""
    length = input_ids.size(1)
    return model(
        input_ids,
        positions_in_sample=torch.arange(length, device=input_ids.device),
        attention_mask=torch.ones(
            length, length, dtype=torch.bool, device=input_ids.device
        ).tril(),
    )


def run_step(
    objective: NextTokenPrediction, batch: PackedBatch | torch.Tensor
) -> torch.Tensor:
    """Time the same forward, cross-entropy and backward work on both paths."""
    objective.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if isinstance(batch, PackedBatch):
            logits = objective.prediction_logits(batch)
            targets = batch.target_ids
        else:
            logits = batched_causal_logits(objective.model, batch[:, :-1])
            targets = batch[:, 1:]
        loss = F.cross_entropy(
            logits.flatten(0, -2), targets.flatten(), ignore_index=SpecialToken.PAD
        )
    loss.backward()
    return logits.detach()


def check_parity(model: LanguageModel, samples: list[torch.Tensor]) -> dict[str, float]:
    """Check valid logits and every parameter gradient with dropout disabled."""
    device = next(model.parameters()).device
    batch = build_next_token_batch({"synthetic": [s.tolist() for s in samples]}).to(
        str(device)
    )
    padded = pad_sequence(samples, batch_first=True).to(device)
    targets = padded[:, 1:]
    objective = NextTokenPrediction(model).eval()
    reference = run_step(objective, padded)[targets != SpecialToken.PAD]
    gradients = [p.grad.clone() for p in model.parameters()]
    packed = run_step(objective, batch)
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


def benchmark(iterations: int) -> None:
    """Report synchronized step latency and useful tokens/sec without data loading."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "The packed attention benchmark requires a CUDA GPU with BF16 support."
        )
    torch.manual_seed(42)
    torch.set_num_threads(4)
    config = ModelConfig(n_layer=4, n_head=4, n_embd=128, context_length=256, dropout=0)
    vocab_size = 4096
    model = LanguageModel(config, vocab_size=vocab_size).cuda()
    lengths = torch.randint(16, 33, (84,)).tolist()
    samples = [torch.randint(1, vocab_size, (n + 1,)) for n in lengths]
    print(json.dumps(check_parity(model, samples)))
    packed = build_next_token_batch({"synthetic": [s.tolist() for s in samples]}).to(
        "cuda"
    )
    padded = pad_sequence(samples, batch_first=True).cuda()
    objective = NextTokenPrediction(model).eval()
    for name, batch in [("padded", padded), ("packed", packed)]:
        for _ in range(3):
            run_step(objective, batch)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(iterations):
            run_step(objective, batch)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        metrics = {
            "layout": name,
            "device": "cuda",
            "ms_per_step": 1000 * elapsed / iterations,
            "tokens_per_second": iterations * sum(lengths) / elapsed,
            "peak_memory_mb": torch.cuda.max_memory_allocated() / 1e6,
        }
        print(json.dumps(metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("iterations must be positive")
    benchmark(args.iterations)
