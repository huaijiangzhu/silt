# Attention parity

Run these commands from the repository root. Use fresh output paths for training.

On a CUDA host with BF16 support, run the synthetic comparison before training.

```sh
uv run --locked --no-group archive python -m benchmarks.attention --device cuda
uv run --locked --no-group archive silt-train --device cuda --config configs/tiny-bf16.json --out runs/gpu-smoke
```

The benchmark checks logits, loss and parameter gradients with dropout off.
It times forward and backward passes on the same preloaded samples, excluding
the optimizer and data loading. Use `--device cpu` to exercise the reference
implementation.
