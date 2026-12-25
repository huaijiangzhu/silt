# Silt

We train tiny language models to generate *silt* — fleeting thoughts
put into words.

Silt is the fine sediment between sand and clay. A passing observation,
a half-formed joke, a thought posted while waiting for the bus. Each one
barely registers as it drifts past in a feed. Over time, they settle into
a layer of everyday language.

**How small can a language model be and still capture the rhythm of a
passing thought?**

Our first experiment trains a character-level Transformer on short posts.
It starts each post from a single beginning-of-sequence token and writes
one character at a time, learning when to stop along with what to say.

## Train and generate

Run these commands from the project root with Python 3.12 and uv. Choose a
new output directory each time. CPU is the default. Use `--device mps` on
Apple Silicon or `--device cuda` on a compatible GPU host.

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests
uv run --locked python training/train.py --out runs/silt-001
uv run --locked python training/generate.py runs/silt-001 --count 5
```

The default sync includes local archiving dependencies. On a training-only host,
add `--no-group archive` to both `uv sync` and `uv run`.

## Training data

One Lance table, `data/documents.lance`, stores `id`, `source`, `timestamp` and
`text` for all documents. Training defaults to the primary account. Pass
`--source essay` for one source, `--source essay paper` for several, or
`--source all` for the entire snapshot. Lance filters by source and loads only
the selected source labels and texts into memory, in table order.

Training holds out 5% of distinct documents by default, rounded down with a minimum of one.
Exact copies stay together. `CharacterTokenizer` builds a shared alphabet from
the selected documents and restores it from the checkpoint for generation.
Each Unicode grapheme cluster, including a combined emoji, occupies one token.
`DocumentDataset` splits each document into samples with one shared boundary
token so every target is predicted once. PyTorch's `DataLoader` groups similar
lengths and right-pads each batch. The loss ignores padding.

### Sampling a mixture

Use `--config training/configs/mixed128.json` with a selection that includes
the source named in `source_weights`. At the start of each epoch, each training
document is kept independently with probability
`source_weight / frequency ** frequency_exponent`. Frequency counts exact text
matches across the selected training sources. The mixed preset uses an exponent
of 0.5 and a weight of 0.5 for chat messages. Each of 16 identical chat messages
has a 1 in 8 chance of being kept, for an average of two per epoch.

Unspecified weights default to 1 and the default exponent is 0. Sampling keeps
all samples from a selected document together and leaves the validation set and
vocabulary unchanged. A separate seeded generator controls document selection.

## Model and training settings

The default preset in `training/configs/default.json` uses 4 layers, 4 heads,
width 64 and a 256-token context. Pass `--config training/configs/tiny.json`
for a 10-step smoke test. Pydantic validates the preset after applying any
`--steps`, `--batch-size`, `--seed` and `--context-length` overrides.
The legacy `--block-size` flag still works. Set `validation_fraction` in the
preset to change the holdout. Separate PyTorch generators control the split
and batch order. Seeds from the old Python sampler produce different splits.

## Run artifacts

Use `--version` to pin the Lance snapshot. Each run writes four files to
the output directory.

- `config.json` records the effective settings, arguments (including sources), alphabet and snapshot.
- `metrics.jsonl` tracks token-weighted training and validation cross-entropy.
- `best.safetensors` stores the weights with the lowest validation loss.
- `last.safetensors` stores the weights after the final optimizer step.

Generation uses the best checkpoint by default. To compare it with the final
weights, run the same generation command twice with `--seed 42` and the same
sample count, adding `--checkpoint last` on the second run. Older runs may
only contain the best checkpoint. Keep these files and generated samples private.

## Local archive

Keep source exports in `data/<source>/raw/`. Preserve originals, record provenance and checksums, and keep derived text separate. Document gaps in coverage. Distinguish personal writing from quoted material, collaborative writing, and generated responses.

## Privacy

This repository tracks only project documentation, uv configuration, ignore rules, training code, and tests by default. Keep archives, reports, credentials, and download links local. Review the staged file list before committing. Never force-add private data.
