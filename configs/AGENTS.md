# Training presets

Keep training hyperparameters in JSON. Validate new presets with
`TrainingConfig` and make a copy for local experiments. The repository
allowlist ignores new presets by default.

The default preset in `configs/default.json` uses 4 layers, 4 heads,
width 64 and a 256-token context. Pass `--config configs/tiny.json`
for a 1,280-token smoke test. The `mixed128.json` AR preset uses width 128, BF16 on CUDA,
2,048 targets per batch and a total of 10 million targets. All training
presets use BF16 on CUDA. Generation loads weights on CPU.

All models use rotary position embeddings. Set `model.rope_theta` to a finite
number greater than one (default 10,000). Each attention head must have an
even number of channels. CUDA FlexAttention training requires at least 16
channels per head. The tiny preset uses two heads at width 32.

Include the source named in `source_weights` when selecting mixed data.
See [sampling](../src/silt/data/AGENTS.md) and
[tokenizer settings](../src/silt/tokenizers/AGENTS.md).

`tokens_per_batch` must be at least `model.context_length`. Use target tokens
for warmup, evaluation intervals and the training budget.

Set `model.type` to `autoregressive` or `mixed_block_diffusion`.
Use `configs/mixed_block_diffusion.json` for mixed training. Set
`training_block_sizes` to a nonempty list of distinct positive integers
that divide `context_length`. Width 1 selects next-token prediction.
Choose a width above 1 from the same list for `tokens_per_block`, the
validation and generation width. A list with one width trains at that
fixed size. Diffusion settings are immutable after parsing.

See [masking and loss](../src/silt/AGENTS.md#mixed-block-diffusion).
