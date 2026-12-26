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
require explicit Unicode BPE settings. Legacy character runs support generation only.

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
`generate.py` and the two sampling loops in `inference/autoregressive.py` and
`inference/diffusion.py`. Both use the byte constraints in `inference/utf8.py`.
 Older runs with
the alphabet or tokenizer embedded in `config.json` and weights in the run
root can still be loaded.

Generation uses the best checkpoint by default. To compare it with the final
weights, run the same generation command twice with `--seed 42` and the same
sample count, adding `--checkpoint last` on the second run. Older runs may
only contain the best checkpoint. Keep these files and generated samples private.

When changing checkpoint formats, test both the new round trip and legacy
loading. Run `uv run --locked python -m unittest discover -s tests` from the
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
BOS and the repeated boundary input. Draw a uniform positive mask count per
sample and a uniform subset of that size. Weight each masked loss by length
divided by mask count, then normalize by total clean tokens. This is the
mask-count form of the linear absorbing objective for a time-independent
predictor. The feedback coin is per batch and shares the same corrupted
canvas between passes. Keep the first forward outside autograd.

Validation replays fixed masks and feedback draws. Treat `val_loss` as a
denoising objective, not an AR log likelihood. Do not convert it to AR BPB
or perplexity. `tokens_seen` measures clean positions including visible ones.
Generation starts with `sample_length` masks, reveals one token per row per
step and decodes up to EOS. Finish a UTF-8 scalar before sampling elsewhere.
