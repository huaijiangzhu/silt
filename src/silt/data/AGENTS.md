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
`DocumentDataset` splits each document into samples with one shared boundary
token so every transition occurs once per selected document. The sampler
shuffles whole samples and greedily fills a token budget. The collator shifts
inputs and targets within each sample before concatenation. Positions restart
at zero and cumulative offsets delimit causal attention. No padding is needed.

## Sampling a mixture

Use `--config configs/mixed128.json` with a selection that includes
the source named in `source_weights`. At the start of each epoch, each training
document is kept independently with probability
`source_weight / frequency ** frequency_exponent`. Frequency counts exact text
matches across the selected training sources. The mixed preset uses an exponent
of 0.5 and a weight of 0.5 for chat messages. Each of 16 identical chat messages
has a 1 in 8 chance of being kept, for an average of two per epoch.

Unspecified weights default to 1 and the default exponent is 0. Sampling keeps
all samples from a selected document together and leaves the validation set and
vocabulary unchanged. A separate seeded generator controls document selection.

When changing the sampler or collator, test that a long document contributes
one EOS target and that no target crosses a sample boundary.

## Permutation AR

[Appendix 12](https://arxiv.org/pdf/2507.15857#page=18) describes the order
augmentation. Order zero is left-to-right. For each other order i, add independent
Gaussian noise with standard deviation i to the target indices and sort once.
Each training sample draws a uniform index from this fixed bank. Restrict the
chosen order to the sample length, preserving the relative order of the remaining
indices. Short samples can have duplicate orders.

Keep the first input (BOS or the shared boundary token) fixed. Reorder all
targets including EOS, then shift them to construct the remaining inputs.
Carry original input position IDs through the same permutation. The causal mask
still follows the packed sequence order. No target position is supplied.
Validation and generation always follow the original order.
