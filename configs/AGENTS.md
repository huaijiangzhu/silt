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

All models use rotary position embeddings. Set `model.rope_theta` to a finite
number greater than one (default 10,000). Each attention head must have an
even number of channels. CUDA FlexAttention training requires at least 16
channels per head.

See [sampling](../src/silt/data/AGENTS.md) and
[tokenizer settings](../src/silt/tokenizers/AGENTS.md).

`token_mixture` sets the expected share of training targets per source.
Normalize positive relative weights over selected sources with training data.
Each unspecified source gets weight 1.

`document_selection` chooses which rows are eligible within each training
source. Both presets default to `{"type":"downsample_duplicates","exponent":0.5}`.
Replace that rule with `{"type":"all"}` for a full shuffle without counting
duplicates. Set `by_source` to override specific sources. For example, to
discount copies only in one source, use the following selection.

```json
{
  "default": {"type": "all"},
  "by_source": {
    "chat": {"type": "downsample_duplicates", "exponent": 0.5}
  }
}
```

The exponent must be in (0, 1]. Validation always visits all held-out rows
in source order.

Set `tokens_per_batch` to any positive integer. Each update draws that many
target tokens across sources in one multinomial draw using `token_mixture`.
Individual counts fluctuate and can be zero. Changing `model.context_length`
preserves the allocation and only changes sample boundaries.
`model.context_length` limits the size of an independent attention segment.
At context length 256 each sample can have 256 targets for pure AR and 255
for mixed diffusion, which includes BOS or a carry token in the first block.
Use target tokens for warmup, evaluation intervals and the training budget.

## Tokenization and CPU prefetch

Both presets use `tokenization_workers: 6` across the whole training split.
The loaders divide workers evenly among sources in snapshot order, giving
one extra worker to each of the first sources until none remain. Sources
without an assigned worker encode on demand in the training process.
Validation reuses one separate worker across all sources.

`documents_per_tokenization_batch` caps the number of complete texts sent
to a worker in one task (256 in both presets). Training also caps each
task at the number of rows in that source. `prefetch_depth` limits
outstanding tasks per worker (2 by default). Set it to 0 to encode one
document at a time synchronously for both splits. `num_threads` controls
PyTorch CPU operations in the training process.

## Schedule and objectives

Both presets evaluate every 10 million targets and at the final update.
Adjust `eval_interval_tokens` for shorter runs.

The `seeds` object names the model, DataLoader, source selection and document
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
