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
Apple Silicon or `--device cuda` with a BF16 preset on a compatible GPU host.

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests
uv run --locked silt-train --out runs/silt-001
uv run --locked silt-generate runs/silt-001 --count 5
```

The default sync includes local archiving dependencies. On a training-only host,
add `--no-group archive` to both `uv sync` and `uv run`.

## Training data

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
Exact copies stay together. `CharacterTokenizer` builds a shared alphabet from
the selected documents and restores it from the checkpoint for generation.
Each Unicode grapheme cluster, including a combined emoji, occupies one token.
`DocumentDataset` splits each document into samples with one shared boundary
token so every transition occurs once per selected document. The sampler
shuffles whole samples and greedily fills a token budget. The collator shifts
inputs and targets within each sample before concatenation. Positions restart
at zero and cumulative offsets delimit causal attention. No padding is needed.

The training loop calls `model(batch.input_ids, packing=batch.packing)` and
keeps targets in the loss function. The padded benchmark passes a 2D token
tensor to `model(input_ids)`. Generation calls `model.next_token_logits(input_ids)`
to project just the final position of each row. `Transformer` returns contextual
hidden states. `LanguageModel.lm_head` projects them to vocabulary logits. New checkpoints place the backbone under `transformer.`.
The generator also reads older checkpoints with unprefixed keys.

### Weight tying

`model.tie_word_embeddings` defaults to `true`, including for older runs.
The bias-free LM head shares the token embedding parameter. Safetensors
stores that matrix once. For an ablation, copy the preset, set only
`model.tie_word_embeddings` to `false` and use a fresh output directory. This adds
`vocab_size * n_embd` independent weights initialized with a standard deviation
of 0.02.

### Sampling a mixture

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

## Model and training settings

`--config` selects a JSON file that defines all training hyperparameters.
To change a setting, save a new preset and select it with `--config`.

The default preset in `configs/default.json` uses 4 layers, 4 heads,
width 64 and a 256-token context. Pass `--config configs/tiny.json`
for a 1,280-token smoke test. The mixed preset uses width 128, BF16 on CUDA,
2,048 targets per batch and a total of 10 million targets. CPU and MPS use
FP32 and run SDPA independently on each segment. To try the mixed preset
locally, set `precision` to `"fp32"` in a copy. Attention probability dropout is fixed at zero
for parity with PyTorch varlen. Embedding, projection and MLP dropout remain
configurable.

`tokens_per_batch` must be at least `model.context_length`.
`max_training_tokens` sets the stopping threshold. Presets use `warmup_tokens` and
`eval_interval_tokens` for the schedule. Validation runs after updates that
cross an interval and at the end. Training stops after the first complete
batch that reaches or exceeds the threshold. The learning rate schedule stops
at the threshold and metrics record the actual number of targets processed.
The tokenizer and holdout still use the complete selection.

### GPU validation

On a CUDA host with BF16 support, run the synthetic comparison before training.

```sh
uv run --locked --no-group archive python -m benchmarks.attention --device cuda
uv run --locked --no-group archive silt-train --device cuda --config configs/tiny-bf16.json --out runs/gpu-smoke
```

The benchmark checks logits, loss and parameter gradients with dropout off.
It times forward and backward passes on the same preloaded samples, excluding
the optimizer and data loading. Use `--device cpu` to exercise the reference
implementation. Generation uses batched causal SDPA on equal-length prefixes and accepts
older checkpoints.

## Run artifacts

Use `--version` to pin the Lance snapshot. Each run writes four files to
the output directory.

- `config.json` records the effective settings, arguments (including sources), alphabet and snapshot.
- `metrics.jsonl` records token counts, training throughput, loss, per-source validation loss, validation perplexity and peak CUDA memory.
- `best.safetensors` stores the weights with the lowest validation loss.
- `last.safetensors` stores the weights after the final optimizer step.

Generation uses the best checkpoint by default. To compare it with the final
weights, run the same generation command twice with `--seed 42` and the same
sample count, adding `--checkpoint last` on the second run. Older runs may
only contain the best checkpoint. Keep these files and generated samples private.

## Local archive

Keep source exports in `datasets/<source>/raw/`. Preserve originals, record provenance and checksums, and keep derived text separate. Document gaps in coverage. Distinguish personal writing from quoted material, collaborative writing, and generated responses.

## Privacy

This repository tracks only project documentation, uv configuration, ignore rules, training code, and tests by default. Keep archives, reports, credentials, and download links local. Review the staged file list before committing. Never force-add private data.
