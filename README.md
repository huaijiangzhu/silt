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

The training script reads one source from `data/documents.lance` into memory and
holds out 5% of distinct documents by default, rounded down with a minimum of one.
Exact copies stay together. `CharacterTokenizer` builds a shared alphabet from
the whole source and restores it from the checkpoint for generation.
`DocumentDataset` splits each document into samples with one shared boundary
token so every target is predicted once. PyTorch's `DataLoader` groups similar
lengths and right-pads each batch. The loss ignores padding.

## Model and training settings

The default preset in `training/configs/default.json` uses 4 layers, 4 heads,
width 64 and a 256-token context. Pass `--config training/configs/tiny.json`
for a 10-step smoke test. Pydantic validates the preset after applying any
`--steps`, `--batch-size`, `--seed` and `--context-length` overrides.
The legacy `--block-size` flag still works. Set `validation_fraction` in the
preset to change the holdout. Separate PyTorch generators control the split
and batch order. Seeds from the old Python sampler produce different splits.

## Run artifacts

Use `--version` to pin the Lance snapshot. Each run writes three files to
the output directory.

- `config.json` records the effective settings, arguments, alphabet and snapshot.
- `metrics.jsonl` tracks token-weighted training and validation cross-entropy.
- `best.safetensors` stores the weights with the lowest validation loss.

Keep these files and generated samples private.

## Local archive

Keep source exports in `data/<source>/raw/`. Preserve originals, record provenance and checksums, and keep derived text separate. Document gaps in coverage. Distinguish personal writing from quoted material, collaborative writing, and generated responses.

## Privacy

This repository tracks only project documentation, uv configuration, ignore rules, training code, and tests by default. Keep archives, reports, credentials, and download links local. Review the staged file list before committing. Never force-add private data.
