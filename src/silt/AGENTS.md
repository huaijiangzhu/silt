# Training and generation

Keep run settings reproducible. Load hyperparameters from the selected
[preset](../../configs/AGENTS.md) and record runtime arguments separately.
Check the relevant local guidance for changes to [data](data/AGENTS.md),
[tokenizers](tokenizers/AGENTS.md), [models](models/AGENTS.md) or
[training objectives](objectives/AGENTS.md).

## Token accounting

`max_training_tokens` sets the stopping threshold. Presets use `warmup_tokens` and
`eval_interval_tokens` for the schedule. Validation runs after updates that
cross an interval and at the end. Training stops after the first complete
batch that reaches or exceeds the threshold. The learning rate schedule stops
at the threshold. Metrics record cumulative target counts in `tokens_seen`
and `tokens_by_source` before corruption. The source counts sum to the total.
Split documents before sampling. Fit BPE separately with `silt-train-tokenizer`.
Both training objectives require a fitted tokenizer directory.

## Run artifacts

Use `--version` to pin the Lance snapshot. Each run writes the following files
to a fresh output directory.

- `config.json` holds the validated training preset, including the tokenizer path.
- `metadata.json` records the runtime arguments, Lance version, document counts and parameter counts. `params` counts model parameters and `training_params` includes any training-only parameters.
- `tokenizer.json` stores the fitted vocabulary and the ordered merges. Both checkpoints share this file.
- `metrics.jsonl` records token counts, training throughput, loss, per-source validation loss and peak CUDA memory. Both objectives report AR validation perplexity.
- `checkpoints/best.safetensors` stores the weights with the lowest token-weighted AR validation NLL.
- `checkpoints/last.safetensors` stores the weights after the final optimizer step.

Save only `LanguageModel` weights. These snapshots support inference and
initializing another training run. Exact training resumption would also
need the objective state, optimizer and data position.

Generation reads only the model section of the config, the tokenizer and the
selected weights. Keep the CLI in `generate.py`, autoregressive sampling in
`inference/autoregressive.py` and byte constraints in `inference/utf8.py`.

Generation uses the best checkpoint by default. To compare it with the final
weights, run the same generation command twice with `--seed 42` and the same
sample count, adding `--checkpoint last` on the second run. Keep these files and generated samples private.

When changing checkpoint formats, test saving, reloading and generation.
Run `uv run --locked python -m unittest discover -s tests` from the
project root.

## Training and validation

Construct one `LanguageModel`. Wrap it in the selected objective for training.
Clip the gradients of all objective parameters, including the shared model.
Use fused AdamW for both objectives on CUDA. Apply weight decay only to
parameters with two or more dimensions.
Give the objective a clean CPU `PackedBatch` and its zero-based batch index.
Keep that index independent of worker prefetch and validation passes.
Each objective transfers the tensors it needs to the model device.
Divide its summed loss by the number of original targets once per batch.
Keep the reported optimizer step one-based.

For either objective, use `NextTokenPrediction` on clean validation inputs.
Report token-weighted NLL overall and by source. Compute `val_perplexity`
as the exponential of `val_loss`. Select checkpoints by overall NLL.
