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

## Position IDs for permutation AR

The same causal model handles [permuted training batches](../data/AGENTS.md#permutation-ar).
For T predictions the original positions run from 0 through T. A reordered
sample can include position T as an input. Reserve T + 1 learned embeddings,
including for the one-order control. The context limit remains T.
