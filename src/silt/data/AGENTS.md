# Documents and batches

Keep the split deterministic for a fixed snapshot and seed. Both trainers use
`load_document_splits`. Model training loads an existing tokenizer before
sampling so changing the token mixture leaves the vocabulary unchanged.

The `silt.data` package in `src/silt/data/` handles documents, sampling and
batching. Keep local files under the ignored `datasets/` directory. For an
existing checkout, rename the old root `data/` directory to `datasets/` if the
destination does not already exist. Use `--data` for another Lance path.

One Lance table, `datasets/documents.lance`, stores `id`, `source`, `timestamp`,
`text` and nullable `source_split`. Store the publisher's original split in
`source_split` (`train`, `validation`, `test` or null). Keep the same source label
across partitions. For example, select all three partitions of LCCC-base with
`--source lccc_base`. Use `--source essay paper` for several sources and
`--source all` for the whole snapshot.

## Split and vocabulary

A snapshot is the table as it existed at one Lance version. Select the
version once when opening the dataset. Use that version for the split and
for every subsequent document read. The same logical row number can refer
to different documents across versions.

`documents.py` selects rows and reads texts. Require the `source_split`
column even when every value is null. Migrate legacy split labels embedded
in source names before training on those snapshots.

`splits.py` applies the experiment's [split policy](../../../configs/AGENTS.md).
Exact test matches take priority over validation, then training. Keep duplicates
within a split in snapshot order. For random holdouts, sample distinct eligible
texts across sources with the split seed, rounding down with a minimum of one.
A lone distinct candidate stays in training if published validation exists.
Reject empty training or validation sets. Test rows never reach evaluation.

Assign logical row positions before filtering by source. Lance `take` uses
the zero-based position among live rows of the pinned version. Store these
positions in `DocumentSplits`. Exact matching requires a scan of the selected
texts in chunks. Random holdouts also need the distinct candidate texts until
the draw is complete. Keep only the row indices for model training.

Only `silt-train-tokenizer` fits Unicode BPE. Model training encodes a complete
document with BOS and EOS each time it is drawn.

## Loading and batching

Use `with load_training_data(...) as loader` for the lifetime of a run.
Iterate `loader` for training and `loader.validation_batches()` for each
evaluation pass. `dataloader.py` selects the row order and sample limits
for each pass and manages the lifetime of the tokenization pool and batch
prefetcher. Keep sampling and packing independent of the split.

Keep the state of each pass in `batch_iterators.py`. Each call to
`iter(loader)` creates a `TrainingBatchIterator` at batch zero
with a fresh `SampleReader` for each source. Each reader tracks the first
unconsumed pair, including across tokenization batches. Check the entire
allocation before advancing any reader. Skip sources with zero budget.
Worker count and prefetch depth must preserve the samples, the order of
draws and the model RNG.

Each sample holds one conditioning token followed by its targets. At a cut,
carry the last target into the next sample as input. Never insert BOS or EOS
at a cut. `build_next_token_batch` shifts the samples from all selected
sources independently, then creates three tensors per batch.
`PackedBatch` holds input IDs, target IDs, `positions_in_sample` and per-source
target counts. Positions are int32 and restart at zero for every sample,
including continuations of a long document. The denoising objective uses
`sample_offsets` on CPU. Derive them on demand from the zero positions
and append the exclusive end. Keep attention rules in the
[training objectives](../objectives/AGENTS.md).

List tensors for device transfer in `PackedBatch.named_tensors()` only.
`to()`, `create_buffer()` and `copy_from()` all use that list. Keep CPU metadata
out of it. Allocate each buffer tensor with the shape and dtype of the
corresponding tensor in the first batch. `buffer.copy_from(batch)` reuses
storage and returns a view with the current metadata and fresh lazy offsets.
Use the view only until the next copy.

## Positional sampling

Pass a function or bound method as `sample_token_budget` to `load_training_data`
or `DataLoader` to customize the training mixture. It receives a zero-based
batch index and returns a mapping from training sources to nonnegative
integer target counts totaling `tokens_per_batch`. Omitted sources get zero.
The packing thread can call it ahead of training, and every new iterator
starts at zero. Keep the result deterministic by index. Validation bypasses
this policy.

By default, `TokenBudgetSampler` sorts the selected sources by name
and normalizes their relative weights. Draw the counts for a complete batch
with one multinomial draw over `tokens_per_batch` targets. Seed each draw
with the source selection seed and the zero-based batch index. The allocation
is independent of context length, earlier batches and prefetch depth.

Use `split_to_fit=True` to read the exact number of targets allocated to
each source. Cut a document only at its source's budget boundary or the
per-sample limit. Each source keeps its own cursor. Inspect cumulative
`tokens_by_source` in run metrics for realized shares before diffusion masking.

`shuffle_rows(rows, seed=..., start=...)` addresses document draws
within one source. Each permutation visits every row once, preserving
duplicate frequency. Its first draw determines its seed so a reader can
jump straight to the permutation containing `start`.

Pin source names, snapshot, split, settings and library versions to replay a
run. To resume mid-document, a future checkpoint would also need the document
draw and token offset per source at the last consumed batch, excluding prefetch.

## CPU prefetch

In `parallel_tokenization.py`, one `TokenizationPool` serves all active sources
and both splits. Each worker opens the pinned version once and reads `text`
for a batch of row numbers.
Return separate token ID lists in draw order. Each source has its own bounded
queue of futures. Only consumption submits another request, so a full buffer
leaves workers available to other sources.

In `batch_prefetch.py`, the `BatchPrefetcher` gives each active pass its
own `BatchProducer` when prefetch is enabled.
Only its thread advances the underlying iterator. Wait for space in the
bounded queue before requesting the next batch so `prefetch_depth` also
counts work in progress. Training can pause with its queue full while
validation runs on its own thread. Deliver completed batches in order
before propagating a producer error. Wake and join all producers before
shutting down the shared process pool. A depth of zero runs both stages
on demand in the caller.

## Validation

`ValidationBatchIterator` reads held-out rows in snapshot order within each
source. Finish one source before requesting documents from the next. Keep
each model batch within one source for metrics. Every evaluation starts a
new pass with independent readers and reuses the training pool.

With `split_to_fit=False`, defer a whole sample if it would overflow a
nonempty batch. Keep the final partial batch. If the training budget is
smaller than one sample, evaluate that sample on its own. Both training presets score
clean causal inputs with up to `context_length` targets per sample.
Include every target, including EOS, in the NLL.

## Training batches

Count only consumed batches toward `training_steps`. Pass clean `PackedBatch`
values to the objective. Changing the noise seed must leave every field of the clean batch unchanged.
