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

`documents.py` reads one pinned Lance snapshot. Require the `source_split`
column even when every value is null. Migrate legacy split labels embedded
in source names before training on those snapshots.

`splits.py` applies the experiment's [split policy](../../../configs/AGENTS.md).
Exact test matches take priority over validation, then training. Keep duplicates
within a split in snapshot order. For random holdouts, sample distinct eligible
texts across sources with the split seed, rounding down with a minimum of one.
A lone distinct candidate stays in training if published validation exists.
Reject empty training or validation sets. Test rows never reach evaluation.

Only `silt-train-tokenizer` fits Unicode BPE, using the resulting training texts.
`tokenize_documents` encodes complete documents lazily, including BOS and
EOS. A repeated draw encodes the document again.

## Shared loading pipeline

Choose the split-specific policies in `pipeline.py`. Keep sampling, packing,
collation and masking independent of the split. `PackedDataset` is the only
PyTorch dataset. Pair each source's rows with a restartable index sampler.
Inside `__iter__`, map indices to text, tokenize lazily and create a fresh
`SampleReader` per source. Each reader retains the unfinished document
between requests. A zero budget must never advance the reader.

Each sample holds one conditioning token followed by its targets. At a cut,
carry the last target into the next sample as input. Never insert BOS or EOS
at a cut. `build_next_token_batch` shifts the samples from all selected
sources independently, then concatenates the inputs and labels once.
`PackedBatch` contains those flat token arrays, per-source target counts
and `sample_offsets` including the exclusive end. Leave RoPE positions and
attention rules to the [training objectives](../objectives/AGENTS.md).

## Positional sampling

`TokenBudgetSampler.sample(batch_index)` sorts the selected sources by name
and normalizes their relative weights. Draw the counts for a complete batch
with one multinomial draw over `tokens_per_batch` targets. Seed each draw
with the source selection seed and the zero-based batch index. The allocation
is independent of context length, earlier batches and prefetch depth.

Use `split_to_fit=True` to read the exact number of targets allocated to
each source. Cut a document only at its source's budget boundary or the
per-sample limit. Each source keeps its own cursor. Inspect cumulative
`tokens_by_source` in run metrics for realized shares before diffusion masking.

`ShuffledSampler.sample(start, count)` addresses retained document draws
within one source. Each permutation is seeded by its first draw. With `all`,
jump directly to the containing permutation. With duplicate downsampling,
compute each row's keep probability `frequency ** -exponent` once per source.
Resample independently for each permutation. If no rows survive, draw one
by weight. Seeking reconstructs preceding selection lengths without shuffling
or reading the preceding documents. Sequential training keeps a live iterator.

Pin source names, snapshot, split, settings and library versions to replay a
run. To resume mid-document, a future checkpoint would also need the document
draw and token offset per source at the last consumed batch, excluding prefetch.

## CPU prefetch

Use `DataLoader(batch_size=None)` because each item is a complete batch.
Use one PyTorch worker per loader when prefetching. Additional workers would
duplicate the ordered stream without explicit sharding. Cache the static
selection probabilities in the training dataset. Keep loader seeds independent
of the model RNG. Submit non-blocking transfers on the current CUDA stream.

Training produces exactly `training_steps` batches so prefetching cannot
advance past the final update. Count only consumed targets toward the budget.

## Validation

Use `range(len(texts))` per source. Read every source to completion in the
supplied order. Keep each batch within a single source for metrics. Reuse
the validation worker between evaluations and finish one pass before the next.

With `split_to_fit=False`, defer a whole sample if it would overflow a
nonempty batch. Keep the final partial batch. If the training budget is
smaller than one sample, evaluate that sample on its own. Both training presets score
clean causal inputs with up to `context_length` targets per sample.
Include every target, including EOS, in the NLL.

## Training batches

Start with a clean `PackedBatch` for either objective. For mixed training,
reserve one context position for BOS or a carry token before sampling widths.
Run [masking and block packing](../objectives/AGENTS.md) in the CPU loader
after the source token counts have been determined. Pass only configuration
and data to workers. The model and its trainable objective stay in the
training process.
