# Training and generation

Keep run settings reproducible. Load hyperparameters from the selected
[preset](../../configs/AGENTS.md) and record runtime arguments separately.
Check the relevant local guidance for changes to [data](data/AGENTS.md) or [models](models/AGENTS.md).

## Token accounting

`max_training_tokens` sets the stopping threshold. Presets use `warmup_tokens` and
`eval_interval_tokens` for the schedule. Validation runs after updates that
cross an interval and at the end. Training stops after the first complete
batch that reaches or exceeds the threshold. The learning rate schedule stops
at the threshold and metrics record the actual number of targets processed.
Split documents before sampling.

## Run artifacts

Use `--version` to pin the Lance snapshot. Each run writes four files to
the output directory.

- `config.json` records the effective settings, arguments (including sources), alphabet and snapshot.
- `metrics.jsonl` records token counts, training throughput, loss, per-source validation loss, validation perplexity and peak CUDA memory.
- `best.safetensors` stores the weights with the lowest validation loss.
- `last.safetensors` stores the weights after the final optimizer step.

Generation uses the best checkpoint by default. To compare it with the final
weights, run the same generation command twice with `--seed 42` and the same
sample count, adding `--checkpoint last` on the second run. Older runs may
only contain the best checkpoint. Keep these files and generated samples private.

When changing checkpoint formats, test both the new round trip and legacy
loading. Run `uv run --locked python -m unittest discover -s tests` from the
project root.
