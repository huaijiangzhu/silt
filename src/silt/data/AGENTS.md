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
`TokenizedDocuments` encodes complete documents lazily, including BOS and
EOS. A repeated draw encodes the document again.

## Shared loading pipeline

Choose split-specific policies in `pipeline.py`. Keep sampling, packing
and collation independent of the split. The main process draws row indices
and passes the corresponding strings as keys to `TokenizedDocuments`.
Workers hold the tokenizer and receive only the selected texts. Keep
DataLoader results in submission order and use `collate_fn=list` to retain
variable-length ID lists.

Give each source a fresh `SampleReader` per pass. Its cursor tracks the
first unconsumed pair, including across tokenization batches. A zero token
budget must never advance the reader. Worker count and prefetch depth must
not change the samples, the order of draws or the model RNG.

Each sample holds one conditioning token followed by its targets. At a cut,
carry the last target into the next sample as input. Never insert BOS or EOS
at a cut. `build_next_token_batch` shifts the samples from all selected
sources independently, then creates the input, target and offset tensors
once per model batch.
`PackedBatch` contains those flat token arrays, per-source target counts
and `sample_offsets` including the exclusive end. Leave positions within
samples and attention rules to the [training objectives](../objectives/AGENTS.md).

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

Divide the training worker budget across sources. Each source has an
independent loader so slow consumption of one source cannot accumulate an
unbounded backlog of tokenized documents. Iterate the sampler only in the
parent, and keep the static duplicate retention probabilities there.

Limit each training task to the smaller of the source's row count and
`documents_per_tokenization_batch`. This keeps tiny sources from repeating
many times inside one task. A model update consumes `tokens_per_batch`
targets across sources. Stop after `training_steps` updates and count only
consumed targets. Discard any prefetched remainder.

## Validation

Read validation texts in source order through one shared loader. Bound each
reader by that source's row count, even when one tokenization task spans
sources. Keep each model batch within a single source for metrics. Reuse
the validation worker between evaluations and finish one pass before the next.

With `split_to_fit=False`, defer a whole sample if it would overflow a
nonempty batch. Keep the final partial batch. If the training budget is
smaller than one sample, evaluate that sample on its own. Both training presets score
clean causal inputs with up to `context_length` targets per sample.
Include every target, including EOS, in the NLL.

## Training batches

The training process owns the source readers, budget sampler and step
count. Pass clean `PackedBatch` values to the objective. Changing the noise
seed must leave every field of the clean batch unchanged.
