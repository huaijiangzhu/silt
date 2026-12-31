# Training presets

Keep training hyperparameters in JSON. Validate new presets with
`TrainingConfig` and make a copy for local experiments. The repository
allowlist ignores new presets by default.

`configs/tokenizer.json` is the standalone `TokenizerTrainingConfig` preset.
It defines Unicode BPE settings and a split policy. Each source contributes
equally to BPE fitting, independently of `token_mixture`. Training presets reference
a fitted tokenizer directory via `tokenizer`. Resolve relative directories
from the working directory.

Keep one preset per training objective. The `model` section defines the architecture.
The CLI defaults to `configs/autoregressive.json`. Both presets use four
layers, four heads, width 128, a 256-token context and BF16 on CUDA.
Each run targets 50 million tokens with 2,048 targets per training batch.
Use `tests/fixtures/tiny.json` for short integration tests.

## Model initialization

Both presets use `"initialization": {"type": "random"}` by default. To start
a new run with pretrained weights, copy the preset, use the source run's
`model` settings, and set these two fields in the copy.

```json
{
  "tokenizer": "runs/base",
  "initialization": {
    "type": "checkpoint",
    "run": "runs/base",
    "checkpoint": "best"
  }
}
```

The source directory must contain `config.json`, `tokenizer.json` and the
selected weights under `checkpoints/`. Choose `best` (default) or `last`.
The tokenizer can also come from a separate directory with the same vocabulary
and merge order. Keep the new output directory separate. The new preset
controls the objective, data, optimizer, seeds and schedule from step one.

## Model and sampling

All models use rotary position embeddings. Set `model.rope_theta` to a finite
number greater than one (default 10,000). Each attention head must have an
even number of channels. CUDA FlexAttention training requires at least 16
channels per head.

See [sampling](../src/silt/data/AGENTS.md) and
[tokenizer settings](../src/silt/tokenizers/AGENTS.md).

`token_mixture` sets the expected share of training targets per source.
Normalize positive relative weights over selected sources with training data.
Each unspecified source gets weight 1.

Each permutation includes all training rows from its source. Repeated rows
retain their original frequency. Validation visits all held-out rows in source order.

Set `tokens_per_batch` to any positive integer. Each update draws that many
target tokens across sources in one multinomial draw using `token_mixture`.
Individual counts fluctuate and can be zero. Changing `model.context_length`
preserves the allocation and only changes sample boundaries.
`model.context_length` limits the size of an independent attention segment.
At context length 256 each sample can have 256 targets for pure AR and 255
for mixed diffusion, which includes BOS or a carry token in the first block.
Use target tokens for warmup, evaluation intervals and the training budget.

## CUDA graph replay

The AR preset enables `use_cuda_graph` for training. Set it to `false` in
a copy of the preset to compare with eager updates. Both paths use fused
AdamW and the same token-based schedule. Keep it disabled for masked block
denoising, where the number of model inputs and selected targets can vary
each step. Validation and generation always run outside the graph.

## Tokenization and CPU prefetch

Both presets share `tokenization_workers` (6) across all sources and both
splits. Workers receive row positions in the pinned Lance snapshot.
`documents_per_tokenization_batch` limits each task to 256 documents by
default. Cap each task at the number of rows in its source.

`prefetch_depth` (2) bounds upcoming model batches per active iterator,
including the batch being packed. Training and validation have independent
queues. Each active source can also queue up to
`tokenization_workers * prefetch_depth` read and encode tasks, capped at
the number of tasks needed to cover that source.
Set it to 0 to read and encode one document at a time and pack synchronously.
`num_threads` controls PyTorch CPU operations in the training process.

## Schedule and objectives

Both presets evaluate every 10 million targets and at the final update.
Adjust `eval_interval_tokens` for shorter runs.

The `seeds` object names the model, source selection and document
order streams. Both presets share these seeds. Derive each source's document seed from
`document_order` and its UTF-8 name. Adding another source can change the
mixture without renumbering the original document streams.

The `split` policy is independent of the training seeds. The presets use
`predefined` with a seeded `random` policy for rows with no published label.
Omit `split.unassigned` to require a published label on every selected row.
For a fresh holdout set `split` to
`{"type": "random", "validation_fraction": 0.05, "seed": 42}`.
This draws from eligible training rows and leaves the published validation
and test sets unused. Pin the snapshot and source selection for comparisons.

Set `objective.type` to `next_token_prediction` or `masked_block_denoising`.
Only the second takes `objective.noise_seed` and `objective.block_sizes`.
Use distinct positive integers that divide `model.context_length`. Include
at least one width above 1. Width 1 trains on shifted next tokens.
The mixed preset draws uniformly from 1, 4 and 8. These widths only apply
to training. Both presets use causal next-token likelihood for validation.

See [training objectives](../src/silt/objectives/AGENTS.md).
