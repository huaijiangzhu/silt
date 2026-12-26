# Transformer

Keep causal prediction in `autoregressive.py` and bidirectional denoising in
`diffusion.py`. `AutoregressiveModel` and `DiffusionModel` each own the token embedding,
a `Transformer` and the LM head. Use `LanguageModel` for type annotations that
accept either model. Build models with the fitted tokenizer vocabulary size.
The shared Transformer consumes embeddings in [B, S, D] or [T, D] layout.
Keep noise and feedback in `DiffusionModel.compute_hidden_states`.

## Autoregressive model

The training loop calls `model(batch.input_ids, packing=batch.packing)` and
keeps targets in the loss function. The padded benchmark passes a 2D token
tensor to `model(input_ids)`. Generation calls `model.next_token_logits(input_ids)`
to project just the final position of each row. `Transformer` returns contextual
hidden states. `AutoregressiveModel.lm_head` projects them to vocabulary logits.
Save token and noise embeddings at the model root.
Position embeddings, blocks and final normalization stay under `transformer.`.

Generation uses batched causal SDPA on equal-length prefixes. CPU and MPS
training use FP32 with separate SDPA calls per segment. Keep attention
probability dropout at zero for parity with CUDA varlen. Embedding, projection
and MLP dropout remain configurable.

## Weight tying

`model.tie_word_embeddings` defaults to `true`.
The bias-free LM head shares the token embedding parameter. Safetensors
stores that matrix once. For an ablation, copy the preset, set only
`model.tie_word_embeddings` to `false` and use a fresh output directory. This adds
`vocab_size * n_embd` independent weights initialized with a standard deviation
of 0.02.

After attention changes, follow the [parity checks](../../../benchmarks/AGENTS.md).

## Masked diffusion

For [masked diffusion](../AGENTS.md#masked-diffusion), attend bidirectionally
inside each sample only. The input-only mask ID follows the fitted vocabulary.
Carry the entire previous final hidden tensor, normalized at each position,
into the token embeddings before the next transformer pass. Preserve the
unconditioned first step. See [Loopholing, equations 5–8](https://arxiv.org/abs/2510.19304).

## Block diffusion

For a sample with three blocks A, B and C, train on noisy A′, B′, C′
and clean A, B in one pass. For B′, gather keys and values from A and
B′. For C′, gather from A, B and C′. A clean block sees itself and
earlier clean blocks only. Neither stream may read a different sample.

`BlockPacking` stores the query offsets and key indices once per batch.
CUDA uses varlen attention with distinct query and key offsets. CPU uses
padded keys and an explicit validity mask. For generation, block-causal
attention over a single growing canvas gives the same dependencies.
Check packed logits and gradients against independent prefixes in
`tests/test_block_diffusion.py` when changing either path.

For uniform noise the same number of parameters is used for a learned
timestep vector in place of the mask embedding. Add t times that vector to
each token in a noisy block, including unchanged tokens. Use time zero for
clean prefix copies in packed training and for completed blocks in generation.
