# Training and generation

Keep run settings reproducible. Load hyperparameters from the selected
[preset](../../configs/AGENTS.md) and record runtime arguments separately.
Check the relevant local guidance for changes to [data](data/AGENTS.md),
[tokenizers](tokenizers/AGENTS.md) or [models](models/AGENTS.md).

## Token accounting

`max_training_tokens` sets the stopping threshold. Presets use `warmup_tokens` and
`eval_interval_tokens` for the schedule. Validation runs after updates that
cross an interval and at the end. Training stops after the first complete
batch that reaches or exceeds the threshold. The learning rate schedule stops
at the threshold and metrics record the actual number of targets processed.
Split documents before sampling. Fit BPE on the training split. New presets
require explicit Unicode BPE settings.

## Run artifacts

Use `--version` to pin the Lance snapshot. Each run writes the following files
to a fresh output directory.

- `config.json` holds the validated training preset, including tokenizer settings.
- `metadata.json` records the runtime arguments, Lance version, document counts and parameter count.
- `tokenizer.json` stores the fitted vocabulary and the ordered merges. Both checkpoints share this file.
- `metrics.jsonl` records token counts, training throughput, loss, per-source validation loss, validation perplexity and peak CUDA memory.
- `checkpoints/best.safetensors` stores the weights with the lowest validation loss.
- `checkpoints/last.safetensors` stores the weights after the final optimizer step.

Generation reads the config, tokenizer and selected weights. Keep the CLI in
`generate.py`. The sampling loops in `inference/autoregressive.py`,
`inference/diffusion.py` and `inference/uniform.py` share the byte constraints
in `inference/utf8.py`.

Generation uses the best checkpoint by default. To compare it with the final
weights, run the same generation command twice with `--seed 42` and the same
sample count, adding `--checkpoint last` on the second run. Keep these files and generated samples private.

When changing checkpoint formats, test saving, reloading and generation.
Run `uv run --locked python -m unittest discover -s tests` from the
project root.

## Masked diffusion

`configs/loopholing.json` uses the mixed BF16 preset with a bidirectional
denoiser. Set `model.loopholing.feedback` to `"none"` for plain masked diffusion.
With `"hidden_states"`, sampling carries feedback after the first step.
The nested `self_conditioning_probability` controls only the extra forward
in the denoising loss during training and validation.
Use `configs/mixed128.json` for the AR baseline.
Use the same tokenizer, split, sampling seed and exposure budget for both
denoisers. Extra no-grad forwards still cost compute.

Run from the project root. Replace the example labels with your selected sources, including every weighted source.

```sh
uv run --locked silt-train --device cuda --config configs/loopholing.json --source essay wechat --out runs/loopholing
uv run --locked silt-generate runs/loopholing --seed 42 --count 8
```

For CPU tests use a copy with FP32 and smaller token budgets.

Use packed target IDs as the clean canvas. They include EOS once and exclude
BOS and the repeated boundary input. Sample a time t uniformly in (0, 1] per
sample. Independently mask each target with probability t. The linear absorbing
objective weights each masked loss by 1/t before normalization by the total
number of real tokens. A sample with no masks contributes zero. Do not redraw
its noise. The feedback coin is per batch and shares the same corrupted
canvas between passes. Keep the first forward outside autograd.

Validation replays fixed times, noise and feedback draws. Plain diffusion
starts with `sample_length` masks and reveals one token per row per step.

## Block diffusion

Use `configs/block_diffusion.json`. Draw t once per block, independently of
other blocks. Keep clean prefix copies outside the corruption process. Preserve
the original EOS exactly once and never score unused tail slots. See [the
block attention layout](models/AGENTS.md#block-diffusion).

- `noise_type="masked"` uses the same loss as plain masked diffusion. Fill
  unused positions with input-only masks. Reveal one random position per step.
- `noise_type="uniform"` replaces each selected token with a uniform random
  vocabulary ID. Independently fill unused positions with random IDs. Predict
  the clean token at every real position, including unchanged inputs, using
  cross-entropy. At inference, sample from the uniform prior and refine the
  block using the posterior in [D3PM, Eq. 3](https://arxiv.org/pdf/2107.03006)
  mixed over predicted clean tokens. Use one reverse step per block position.
  Apply UTF-8 constraints only on the final draw.

Freeze completed blocks and allow EOS at any position. Finish the current
block before locating its first EOS in text order. An intermediate random EOS
is not a stop signal. Retire finished rows independently and report context
limit truncations separately. Compare checkpoints with the same evaluation
inputs and generation constraints. Training losses have different meanings
across noise types and cannot be used as comparable perplexities.
