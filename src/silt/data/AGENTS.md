# Documents and batches

Keep the split deterministic for a fixed snapshot and seed. Fit the tokenizer
before sampling so changing the token mixture leaves the vocabulary unchanged.

The `silt.data` package in `src/silt/data/` handles documents, sampling and
batching. Keep local files under the ignored `datasets/` directory. For an
existing checkout, rename the old root `data/` directory to `datasets/` if the
destination does not already exist. Use `--data` for another Lance path.

One Lance table, `datasets/documents.lance`, stores `id`, `source`, `timestamp` and
`text` for all documents. Training defaults to the primary account. Pass
`--source essay` for one source, `--source essay paper` for several, or
`--source all` for all training sources. Lance filters by source and loads only
the selected source labels and texts into memory, in table order.

## Split and vocabulary

`load_document_splits` reads train, validation and test labels from one Lance
snapshot. Select the training name, e.g. `--source lccc_base`. For sources in
`predefined_splits`, use the configured validation rows in snapshot order and
report loss under the training name. Use test text only to exclude exact copies.
Reject explicit requests to train on reserved labels and omit them from `all`.

Keep duplicate rows within each split. Across selected sources, exact test
matches take precedence over validation and validation over training. For the
remaining sources, hold out 5% of eligible distinct texts by default, rounded
down with a minimum of one. If a predefined validation set exists and fewer
than two eligible texts remain, keep those texts for training.
Fit one shared Unicode BPE on the resulting training texts only.
`DocumentDataset` caches each complete tokenized document with BOS and EOS.

## Training mixture

1. `sample_documents` independently repeats shuffled passes over one source.
   Each copy is kept with probability `frequency ** -frequency_exponent`.
   Count exact matches within this source's training split. With exponent 0.5
   each of 16 copies has a 1 in 4 chance of being kept. If a pass would be
   empty, draw one document according to the same probabilities.
2. `pack_sequences` fills groups of exactly `model.context_length` targets
   within each source. Keep filling across passes, including for tiny sources.
   A group holds views of the original documents. Split at the remaining
   capacity and at the model's per-sample limit. Carry the last target into
   the next view as input. Never insert BOS or EOS at a cut.
3. `mix_datasets` selects one source per group according to `token_mixture`.
   Normalize weights across sources with training texts. Unspecified sources
   get weight 1. Only advance the chosen stream. Use a dedicated RNG for
   source selection and one RNG per source for document sampling.
4. `create_dataloader` combines `tokens_per_batch / model.context_length`
   groups without further cuts. `collate_packed_batch` shifts each view
   independently, then flattens the batch. Each view restarts positions
   at zero and has its own attention segment. There is no training padding
   or cross-document target.

The presets combine eight groups of 256 targets per 2,048-target update.
With only the two configured sources selected, their expected target shares
are 30% and 70%. Individual batches fluctuate. Adding sources changes the
normalization. Small sources repeat more often for a given token budget.
Inspect cumulative `tokens_by_source` in the run metrics to verify realized
shares. Counts refer to original targets before diffusion masking.

## Validation

Keep validation finite and in snapshot order per source. Split at the model's
sample limit and greedily batch complete samples, including the partial tail.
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
