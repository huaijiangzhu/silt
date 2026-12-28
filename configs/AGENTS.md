# Training presets

Keep training hyperparameters in JSON. Validate new presets with
`TrainingConfig` and make a copy for local experiments. The repository
allowlist ignores new presets by default.

Keep one preset per training objective. Name the file after `model.type`.
The CLI defaults to `configs/autoregressive.json`. Both presets use four
layers, four heads, width 128, a 256-token context and BF16 on CUDA.
Each run targets 50 million tokens with 2,048 targets per training batch.
Use `tests/fixtures/tiny.json` for short integration tests.

All models use rotary position embeddings. Set `model.rope_theta` to a finite
number greater than one (default 10,000). Each attention head must have an
even number of channels. CUDA FlexAttention training requires at least 16
channels per head.

See [sampling](../src/silt/data/AGENTS.md) and
[tokenizer settings](../src/silt/tokenizers/AGENTS.md).

`sequence_length` sets the number of original prediction targets per source
draw. It defaults to `model.context_length` when omitted. `tokens_per_batch`
must be a multiple of it and cover one full validation sample. `source_weights` are positive relative weights for the source draws.
The default weight for each unspecified training source is 1. An unselected
source has no influence. Use `frequency_exponent` for duplicate downsampling
within each source.

`model.context_length` limits the size of an independent attention segment.
At context length 256 each sample can have 256 targets for pure AR and 255
for mixed diffusion, which includes BOS or a carry token in the first block.
Use target tokens for warmup, evaluation intervals and the training budget.

Set `model.type` to `autoregressive` or `mixed_block_diffusion`.
Use `configs/mixed_block_diffusion.json` for mixed training. Set
`training_block_sizes` to a nonempty list of distinct positive integers
that divide `context_length`. Width 1 selects next-token prediction.
Choose a width above 1 from the same list for `tokens_per_block`, the
validation and generation width. A list with one width trains at that
fixed size. Diffusion settings are immutable after parsing.

See [masking and loss](../src/silt/AGENTS.md#mixed-block-diffusion).
