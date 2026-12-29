# Transformer

Keep causal prediction in `autoregressive.py` and block denoising in
`diffusion.py`. `AutoregressiveModel` and `DiffusionModel` each own the token embedding,
a `Transformer` and the LM head. Use `LanguageModel` for type annotations that
accept either model. Build models with the fitted tokenizer vocabulary size.
The shared Transformer consumes embeddings in [B, S, D] or [T, D] layout.
Use `DiffusionModel.compute_hidden_states` to substitute the input-only mask embedding
for denoising. During validation both models receive `SequencePacking` and
use the token embedding directly with causal attention.

Apply RMSNorm before attention, before the MLP and after the last block.
Each site learns its own scale and uses a fixed epsilon of `1e-5` across
precisions. The new parameter names make strict loading reject older
LayerNorm checkpoints.

## Autoregressive model

The training loop calls `model(batch.input_ids, packing=batch.packing)` and
keeps targets in the loss function. The padded benchmark passes a 2D token
tensor to `model(input_ids)`. Generation calls `model.next_token_logits(input_ids)`
to project just the final position of each row. `Transformer` returns contextual
hidden states. `AutoregressiveModel.lm_head` projects them to vocabulary logits.
Save token and noise embeddings at the model root.
Transformer blocks and final normalization stay under `transformer.`.

Build one attention mask per Transformer forward and share it across heads
and layers. Batched generation uses SDPA with a boolean mask. Block IDs start
at position zero and width one gives the usual causal mask. Packed training and
validation use compiled FlexAttention with a BlockMask on CUDA. Keep attention
probability dropout at zero for parity with batched SDPA. Embedding, projection
and MLP dropout remain configurable.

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

## Block diffusion

Pack three blocks as [A, B, A′, B′, C′]. B′ sees clean A and noisy B′.
The first position of both A and A′ is BOS or the carry token. Keep those
copies separate so A′ cannot read clean targets through BOS. RoPE positions
coincide for clean and noisy copies. At width 1 the queries are the shifted
inputs in causal order.

`BlockPacking.from_clean_prefixes` derives RoPE positions and the two
visible ranges for each query. Pass the original K and V to FlexAttention.
Keep sample isolation and causal or block visibility in the packing's
`allows_attention` method. Check the masks on CPU and compare packed logits
and gradients against independent prefixes on CUDA in `tests/test_mixed_blocks.py`.
