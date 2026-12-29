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

`model(input_ids, packing=batch.packing)` scores clean packed tokens.
`model(input_ids)` takes a two-dimensional batch of equal-length prefixes.
Generation calls `model.next_token_logits(input_ids)` to project only the last
position of each prefix. The Transformer consumes embeddings shaped
`[B, S, D]` or `[T, D]` and returns hidden states of the same shape.

Build one attention mask per Transformer forward and share it across heads
and layers. Batched generation uses SDPA with a causal mask. For packed
training and validation, accept any `AttentionLayout` providing position
IDs and an `allows_attention` predicate. Use it to build a FlexAttention
`BlockMask` on CUDA. Keep attention probability dropout at zero for parity
with SDPA. Embedding, projection and MLP dropout remain configurable.

## Rotary position embeddings

Call `self.rotary_position_embedding(position_ids)` once per Transformer pass.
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
