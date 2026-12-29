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
at the threshold. Metrics record cumulative target counts in `tokens_seen`
and `tokens_by_source` before corruption. The source counts sum to the total.
Split documents before sampling. Fit BPE separately with `silt-train-tokenizer`.
Both model objectives require a fitted tokenizer directory.

## Run artifacts

Use `--version` to pin the Lance snapshot. Each run writes the following files
to a fresh output directory.

- `config.json` holds the validated training preset, including the tokenizer path.
- `metadata.json` records the runtime arguments, Lance version, document counts and parameter count.
- `tokenizer.json` stores the fitted vocabulary and the ordered merges. Both checkpoints share this file.
- `metrics.jsonl` records token counts, training throughput, loss, per-source validation loss and peak CUDA memory. Both objectives report AR validation perplexity.
- `checkpoints/best.safetensors` stores the weights with the lowest token-weighted AR validation NLL.
- `checkpoints/last.safetensors` stores the weights after the final optimizer step.

Generation reads the config, tokenizer and selected weights. Keep the CLI in
`generate.py`. The sampling loops in `inference/autoregressive.py` and
`inference/diffusion.py` share the byte constraints
in `inference/utf8.py`.

Generation uses the best checkpoint by default. To compare it with the final
weights, run the same generation command twice with `--seed 42` and the same
sample count, adding `--checkpoint last` on the second run. Keep these files and generated samples private.

When changing checkpoint formats, test saving, reloading and generation.
Run `uv run --locked python -m unittest discover -s tests` from the
project root.

## Mixed block diffusion

Choose a training width uniformly per sample after batching. Width 1
uses shifted next-token cross-entropy with weight one on every target.
For larger widths, draw a fresh t uniformly in (0, 1] per block. Mask
each real target independently with probability t and weight selected
losses by 1/t. Keep blocks with no masks. The denominator counts all
original targets once, including EOS. Keep this weighted loss for training.
For both models, `val_loss` and `val_loss_by_source` measure next-token NLL
on clean causal prefixes. Report `val_perplexity` as the exponential of
`val_loss`. Older mixed checkpoints were scored with a denoising loss.
Re-evaluate their weights before comparing validation scores.

Keep [packing and masking](data/AGENTS.md#mixed-block-batches) separate
from the forward pass in `diffusion.py`. During generation, BOS occupies the first slot of the first block. At
width four, generate three tokens first and four per subsequent block.
Keep completed blocks frozen, reveal one token per row per step and finish
the current block before locating its first EOS in text order.
