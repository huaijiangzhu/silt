# Attention parity

Run these commands from the repository root. Use fresh output paths for training.

On a CUDA host with BF16 support, run the synthetic comparison before training.

```sh
uv run --locked --no-group archive python -m benchmarks.attention --device cuda
uv run --locked --no-group archive silt-train --device cuda --config configs/tiny.json --out runs/gpu-smoke
```

The benchmark checks logits, loss and parameter gradients with dropout off.
It times forward and backward passes on the same preloaded samples, excluding
the optimizer and data loading. Run the full suite on the same CUDA host
to exercise packed AR and diffusion training. On CPU, CUDA tests are skipped
and the suite still checks packing, masking, checkpoint I/O and generation.
