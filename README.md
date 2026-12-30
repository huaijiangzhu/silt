# Silt

We train tiny language models to generate *silt* — fleeting thoughts
put into words.

Silt is the fine sediment between sand and clay. A passing observation,
a half-formed joke, a thought posted while waiting for the bus. Each one
barely registers as it drifts past in a feed. Over time, they settle into
a layer of everyday language.

**How small can a language model be and still capture the rhythm of a
passing thought?**

We train a small Transformer on short posts. It starts each post from a
beginning-of-sequence token and writes one token at a time, learning when
to stop along with what to say.

## Train and generate

Prepare a Lance table with `source`, `text` and `source_split` columns at
`datasets/documents.lance`, or pass `--data` to select another path.
Set `source_split` to null for rows without a [published split](src/silt/data/AGENTS.md#split-and-vocabulary).
The example uses a source named `essay`. Replace it with a source in your table.

Run these commands from the project root with Python 3.12 and uv. Choose a
new directory for each tokenizer or model run. Tokenizer training and generation
work on CPU. Model training and validation require a CUDA GPU with BF16 and
FlexAttention support.

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests
uv run --locked silt-train-tokenizer --source essay --out tokenizers/silt-v1
uv run --locked silt-train --source essay --out runs/silt-001
uv run --locked silt-generate runs/silt-001 --count 5
```

Train the [tokenizer](configs/tokenizer.json) once. Omit `--source` on
`silt-train-tokenizer` to give all sources equal weight. Both training presets load
`tokenizers/silt-v1` from the working directory. To reuse another vocabulary,
set `tokenizer` in your training preset to the directory containing `tokenizer.json`.

The default sync includes local archiving dependencies. On a training-only host,
add `--no-group archive` to both `uv sync` and `uv run`.

Use `--source` with one or more training labels or `all` for all training sources.
Pin a snapshot with `--version`. Training defaults to
[next-token prediction](configs/autoregressive.json). To mix in
[masked block denoising](configs/mixed_block_diffusion.json), pass
`--config configs/mixed_block_diffusion.json`. Both presets train the same
language model and use autoregressive validation and generation.

Generation uses the best validation checkpoint by default. Add
`--checkpoint last` to sample from the final training step. Keep fitted tokenizers, run files
and generated text private.

## Local archive

Keep source exports in `datasets/<source>/raw/`. Preserve originals, record provenance and checksums, and keep derived text separate. Document gaps in coverage. Distinguish personal writing from quoted material, collaborative writing, and generated responses.

## Privacy

This repository tracks only project documentation, uv configuration, ignore rules, training code, and tests by default. Keep archives, reports, credentials, and download links local. Review the staged file list before committing. Never force-add private data.
