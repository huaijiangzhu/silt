# Documents and batches

Keep the split deterministic for a fixed snapshot and seed. Fit the tokenizer
before sampling so changing source weights leaves the vocabulary unchanged.

The `silt.data` package in `src/silt/data/` handles documents, sampling and
batching. Keep local files under the ignored `datasets/` directory. For an
existing checkout, rename the old root `data/` directory to `datasets/` if the
destination does not already exist. Use `--data` for another Lance path.

One Lance table, `datasets/documents.lance`, stores `id`, `source`, `timestamp` and
`text` for all documents. Training defaults to the primary account. Pass
`--source essay` for one source, `--source essay paper` for several, or
`--source all` for the entire snapshot. Lance filters by source and loads only
the selected source labels and texts into memory, in table order.

Training holds out 5% of distinct documents by default, rounded down with a minimum of one.
Exact copies stay together. The training split determines the Unicode BPE
vocabulary before epoch sampling.

`load_training_data` in `pipeline.py` builds the training iterator and a stable
validation loader per source from the same split. `DocumentDataset` caches each
complete tokenized document once, including BOS and EOS. Select documents
before calling `split_into_samples`. Consecutive samples share one boundary
token so every transition occurs once per selected document. The batch sampler
shuffles whole samples and greedily fills a token budget. The collator shifts
inputs and targets within each sample before concatenation. Positions restart
at zero and sample offsets delimit the original samples.
For AR, the local position gives the distance to the first visible key. The collator does not pad.

## Sampling a mixture

Both presets apply `source_weights` only to the sources selected with
`--source`. At the start of each epoch, each training
document is kept independently with probability
`source_weight / frequency ** frequency_exponent`. Frequency counts exact text
matches across the selected training sources. Both presets use an exponent
of 0.5 and a weight of 0.5 for chat messages. Each of 16 identical chat messages
has a 1 in 8 chance of being kept, for an average of two per epoch.

Unspecified weights default to 1 and the default exponent is 0. Every sample
from a selected document participates in the epoch, even when shuffled into
different batches. Sampling leaves validation and the vocabulary unchanged.
A separate seeded generator controls document selection.

When changing the sampler or collator, test that a long document contributes
one EOS target and that no target crosses a sample boundary.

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
