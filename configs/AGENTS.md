# Training presets

Keep training hyperparameters in JSON. Validate new presets with
`TrainingConfig` and make a copy for local experiments. The repository
allowlist ignores new presets by default.

The default preset in `configs/default.json` uses 4 layers, 4 heads,
width 64 and a 256-token context. Pass `--config configs/tiny.json`
for a 1,280-token smoke test. The mixed preset uses width 128, BF16 on CUDA,
2,048 targets per batch and a total of 10 million targets. CPU and MPS use
FP32 and run SDPA independently on each segment. To try the mixed preset
locally, set `precision` to `"fp32"` in a copy.

The mixed preset uses rotary position embeddings with `model.rope_theta`
set to 10,000. To run the absolute-position baseline, change
`model.position_embedding` to `"learned"` and remove `model.rope_theta`.
Presets without an explicit position encoding default to learned positions.

Include the source named in `source_weights` when selecting mixed data.
See [sampling](../src/silt/data/AGENTS.md) and
[tokenizer settings](../src/silt/tokenizers/AGENTS.md).

`tokens_per_batch` must be at least `model.context_length`. Use target tokens
for warmup, evaluation intervals and the training budget.

Set `model.type` to `autoregressive` or `diffusion`. Only diffusion
takes `model.sample_length` and the `model.loopholing` settings.
Set `model.loopholing.feedback` to `"none"` (default) for plain diffusion.
With `"hidden_states"`, sampling
carries hidden states after the first step even when the training
`self_conditioning_probability` is zero.
Keep shared fields in `ModelConfig` and model-specific validation in its subclasses.
