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
Create one-shot iterators inside `__iter__` so independent readers never
share a document cursor or a partial group. Map selected indices to text
before `tokenize_documents` and `pack_documents`. The source sampler supplies
only indices into the ordered sources. `PackedDataset` advances the selected
source and attaches its name and the absolute group index before DataLoader
batches the groups.

A group contains samples from one source with at most `model.context_length`
targets in total. Each sample is a view containing its conditioning token
plus its targets. When cutting a long document, carry the last target into
the next sample as input. Never insert BOS or EOS at a cut. Each sample
restarts positions and has its own attention segment.

`DataLoader` takes `tokens_per_batch // model.context_length` groups at a
time. `build_next_token_batch` pairs each input with its successor within
the same sample, then packs the pairs and counts targets by source.
For mixed training, `build_denoising_batch` creates a local noise generator
from the configured seed and the first group index in the batch. An earlier
batch's mask draws cannot advance this generator.
See [mixed block batches](#mixed-block-batches).

## Positional sampling

Both samplers in `sampler.py` expose `sample(start, count)` over an
infinite stream of zero-based indices. A slice must match the same positions
in a sequential read, regardless of how reads are split or interleaved.
Pin source names, snapshot, split, settings and library versions to replay a run.

1. `ShuffledSampler` counts retained document draws within one source.
   Each permutation is seeded by its first draw. With `all`, jump directly
   to the containing permutation. With duplicate downsampling, compute
   each row's keep probability `frequency ** -exponent` once per source.
   Resample independently for each permutation. If no rows survive, draw
   one by weight. Random access then requires reconstructing preceding
   selection lengths, without shuffling them or reading their text.
   Training keeps a live iterator and never replays earlier draws.
2. With `split_to_fit=True`, fill every group exactly. Carry unfinished
   documents forward and continue sampling until the group is full.
3. In `pipeline.py`, sort the training sources by name and build the weights
   in the same order. `WeightedSampler` draws indices with replacement
   according to `token_mixture`. Each iteration stops after `num_samples`
   draws. One draw advances one source by one full group. Map each float64
   uniform to a source by its cumulative weight so every draw consumes
   exactly one PCG64 step.

A document draw index does not locate a token inside a partially consumed
document. A future data checkpoint would also need that token offset per
source and the number of consumed groups, excluding prefetched work.

The presets combine eight groups of 256 targets per 2,048-target update.
With only the two configured sources selected, their expected target shares
are 30% and 70%. Individual batches fluctuate. Adding sources changes the
normalization. Small sources repeat more often for a given token budget.
Inspect cumulative `tokens_by_source` in the run metrics to verify realized
shares. Counts refer to original targets before diffusion masking.

## CPU prefetch

Use one PyTorch worker per loader when prefetching. Each iterable owns
one ordered stream. Additional workers would duplicate the stream without
explicit sharding. Cache the static selection probabilities in the training
dataset. Start all iterators in the worker. Keep loader seeds independent
of the model RNG. The consumer submits
non-blocking transfers on the current CUDA stream.

Training uses a single finite pass over exactly `training_steps * groups_per_batch`
items, so prefetching cannot advance past the final complete batch. Count
only consumed targets toward the budget, including those left unmasked.

## Validation

Use `range(len(texts))` per source and omit `source_sampler`. Each call to
`validation_batches()` reads every source to completion in the supplied
order. Reuse the validation worker between evaluations and finish one pass
before starting the next.
With `split_to_fit=False`, cut documents only at the sample limit.
If the next sample does not fit, end the group early without padding.
Keep the final partial group and the final partial batch.

When one DataLoader batch spans multiple sources,
`build_next_token_batches_by_source` keeps each source separate for metrics.
Both models use clean shifted inputs and causal `SequencePacking` with up to `context_length`
targets per sample. Include every target, including EOS, in the NLL.
The extra position reserved for mixed denoising applies only during training.

## Mixed block batches

`pack_mixed_blocks` in `diffusion/blocks.py` maps each original target to one
prediction slot. Split before drawing widths, reserving the first of
`context_length` positions for BOS or a carry token. Width 1 keeps the
shifted input stream. At larger widths keep position zero visible inside
the first block and exclude it from masking and loss. Never borrow text
from another sample to fill a tail.
See [block attention](../models/AGENTS.md#block-diffusion).

`build_denoising_batch` in `diffusion/masking.py` accepts the same groups
as `build_next_token_batch`. It pairs tokens within each sample before
sampling widths and draws noise only for real diffusion targets.
A partial block with one token still uses its sampled width.
Only width 1 receives AR supervision. Keep the prediction slots,
labels and weights in identical order. See `tests/test_masking.py`.
