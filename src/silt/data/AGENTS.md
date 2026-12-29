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
`DocumentDataset` keeps the split's raw texts in memory. Indexing a row encodes
the complete document with BOS and EOS. Keep the resulting tensor only while
its samples are in use. A repeated draw encodes the document again.

## Training mixture

1. `sample_documents` independently repeats shuffled passes over one source.
   Each copy is kept with probability `frequency ** -frequency_exponent`.
   Count exact matches within this source's training split. With exponent 0.5
   each of 16 copies has a 1 in 4 chance of being kept. If a pass would be
   empty, draw one document according to the same probabilities. Draw indices
   before encoding so skipped rows and idle sources cost no tokenization.
2. `pack_sequences` fills groups of exactly `model.context_length` targets
   within each source. Keep filling across passes, including for tiny sources.
   A group holds views of the original documents. Split at the remaining
   capacity and at the model's per-sample limit. Carry the last target into
   the next view as input. Never insert BOS or EOS at a cut.
3. `mix_datasets` selects one source per group according to `token_mixture`.
   Normalize weights across sources with training texts. Unspecified sources
   get weight 1. Only advance the chosen stream. Use a dedicated RNG for
   source selection and one RNG per source for document sampling.
4. Each `TrainingDataset` item contains one source and a group of
   `model.context_length` targets. PyTorch's `DataLoader` takes
   `tokens_per_batch // model.context_length` items per batch.
   `TrainingCollator` accounts for the sources and calls `collate_packed_batch`
   to shift each view independently. Each view restarts positions at zero
   and has its own attention segment. There is no training padding or
   cross-document target. Mixed diffusion also samples block widths and
   masks and computes attention ranges and weighted targets here.

The presets combine eight groups of 256 targets per 2,048-target update.
With only the two configured sources selected, their expected target shares
are 30% and 70%. Individual batches fluctuate. Adding sources changes the
normalization. Small sources repeat more often for a given token budget.
Inspect cumulative `tokens_by_source` in the run metrics to verify realized
shares. Counts refer to original targets before diffusion masking.

## CPU prefetch

Use one PyTorch worker per loader when prefetching. Each iterable owns
one ordered stream. Additional workers would duplicate the stream without
explicit sharding. Construct the iterators and sampling RNGs in the worker.
Keep loader seeds independent of the model RNG. The consumer submits
non-blocking transfers on the current CUDA stream.

Training uses a single finite pass over exactly `training_steps * groups_per_batch`
items, so prefetching cannot advance past the final complete batch. Count
only consumed targets toward the budget, including those left unmasked.

## Validation

`ValidationDataset` traverses all sources in order. Reset the validation noise
generator once per pass, including when the worker persists across passes.
Use `batch_size=None` for this loader because `batch_validation_samples`
already groups variable-length samples by their actual target counts.
Encode documents in snapshot order and split at the model's sample limit.
Emit a full batch immediately and keep each source's partial tail separate.
Do not resample, reweight, or split at training group boundaries. Test
that every transition including EOS appears exactly once.

## Mixed block batches

`pack_mixed_blocks` in `diffusion/blocks.py` maps each original target to one
prediction slot. Split before drawing widths, reserving the first of
`context_length` positions for BOS or a carry token. Width 1 keeps the
shifted input stream. At larger widths keep position zero visible inside
the first block and exclude it from masking and loss. Never borrow text
from another sample to fill a tail.
See [block attention](../models/AGENTS.md#block-diffusion).

`prepare_denoising_batch` in `diffusion/masking.py` draws noise only for real
diffusion targets. A partial block with one token still uses its sampled
width. Only width 1 receives AR supervision. Keep the prediction slots,
labels and weights in identical order. See `tests/test_masking.py`.
