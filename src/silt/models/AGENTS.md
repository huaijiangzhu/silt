# Transformer

`LanguageModel` owns the token embedding, Transformer and LM head. Construct
it from `ModelConfig` and the fitted tokenizer vocabulary size. Keep block
corruption, loss functions and any extra trainable vectors in
[objectives](../objectives/AGENTS.md).

Apply RMSNorm before attention, before the MLP and after the last block.
Each site learns its own scale and uses a fixed epsilon of `1e-5` across
precisions. The new parameter names make strict loading reject older
LayerNorm checkpoints.

## Inputs and attention

Call `model(input_ids, positions_in_sample=..., attention_mask=...)` for all token
logits. The Transformer accepts embedded tokens with the same two keyword
arguments. Each entry in `positions_in_sample` counts from the start of
the sample, including its BOS or carry token at zero. Copies of a token
share its position even when stored at different packed indices.
The Transformer looks up rotations once and reuses the caller's mask at
every layer. Keep sample boundaries and visibility rules outside the model.

Packed training and validation use `[T, D]` embeddings with a FlexAttention
`BlockMask` on CUDA. [Objectives](../objectives/AGENTS.md) supply the mask
and positions. Generation uses `[B, S, D]` embeddings with an SDPA boolean
mask. `inference/autoregressive.py` builds causal visibility and projects
only the final position of each prefix.

Keep attention probability dropout at zero for parity with SDPA. Embedding,
projection and MLP dropout remain configurable.

## Rotary position embeddings

Call `self.rotary_position_embedding(positions_in_sample)` once per Transformer pass.
Share the resulting complex tensor across layers. Packed samples and generation
rows each start at position zero. Apply `apply_rope` to queries and keys only.
Keep the rotation math and nonpersistent buffer in
`rotary_position_embedding.py`. Rebuild the table
from `model.rope_theta` on load. Checkpoints with a learned position table
are incompatible.

## Weight tying

`model.tie_word_embeddings` defaults to `true`.
The bias-free LM head shares the token embedding parameter. Safetensors
stores that matrix once. For an ablation, copy the preset, set only
`model.tie_word_embeddings` to `false` and use a fresh output directory. This adds
`vocab_size * n_embd` independent weights initialized with a standard deviation
of 0.02.

After attention changes, follow the [parity checks](../../../benchmarks/AGENTS.md).
