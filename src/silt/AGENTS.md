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
initializing another training run. `initialize_model` in `checkpoint.py`
matches the model configuration and full tokenizer state before loading
weights. Construct the objective and optimizer afterward. Start a fresh
schedule, data iterator and metric history. Exact training resumption would
also need the objective state, optimizer and data position.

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
Give the training step a clean CPU `PackedBatch` and its zero-based batch index.
Keep that index independent of worker prefetch and validation passes.
Eager objectives transfer the tensors they need to the model device.
Divide the objective's summed loss by the number of original targets once per batch.
Keep the reported optimizer step one-based.

For either objective, use `NextTokenPrediction` on clean validation inputs.
Report token-weighted NLL overall and by source. Compute `val_perplexity`
as the exponential of `val_loss`. Select checkpoints by overall NLL.

## CUDA graph replay

Keep forward, backward, clipping and fused AdamW together in `TrainingStep`.
Decorate `TrainingStep.__call__` with `@capture_cuda_graph`. Each AR step
with replay enabled owns its graph, stream and buffers. Use the first full
batch to create the buffer with `batch.create_buffer(device)`. Keep batch
field names and dtypes in the data layer. Before each update, refresh the
buffer with `copy_from(batch)` and set the scheduled learning rate separately.
Run the same update eagerly when replay is disabled.

The first three updates warm up the capture stream using real batches.
Wait for their inputs on the capture stream and their results on the
training stream. Capture the next update once and replay it on that batch
and each later one. Clone the loss after replay so metrics can keep previous
values when the graph overwrites its output buffer.
The graph uses the same parameter and optimizer storage through validation.
Keep CPU sampling, logging, validation and checkpoint writes outside capture.
After validation, restore training mode before the next update. Compare
eager and captured updates with `tests/test_training_step.py` on CUDA.
