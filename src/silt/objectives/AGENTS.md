# Training objectives

Both objectives wrap the same `LanguageModel` and return a summed loss.
`NextTokenPrediction` scores each shifted target including EOS. Use it for
validation regardless of the training objective.

## Masked block denoising

`build_denoising_batch` consumes a clean `PackedBatch` in the CPU loader.
Seed its generator with `objective.noise_seed` plus the batch index. Draw a
width uniformly per sample. Width 1 keeps the shifted inputs and scores
every target with weight one.

For wider blocks, draw an independent time t uniformly in (0, 1] per block.
Mask each real target independently with probability t and weight its loss
by 1/t when selected. Keep blocks with zero masked tokens. Fill partial tails
with unscored masks. The denominator counts every original target once,
including EOS. Keep prediction slots, labels and weights in the same order.

`MaskedBlockDenoising` owns the input-only mask embedding. Replace
`MASK_ID` with that vector before applying the Transformer. Keep it out of
the tokenizer, output vocabulary and language model checkpoint. Project
only the supervised hidden states through the shared LM head.

## Block attention

`pack_mixed_blocks` packs three blocks as [A, B, A′, B′, C′]. B′ sees
clean A and noisy B′. The first position of both A and A′ is BOS or the
carry token. Keep those copies separate so A′ cannot read clean answers
through BOS. RoPE positions coincide for clean and noisy copies.

`BlockPacking.from_clean_prefixes` derives the two visible ranges per query.
Keep sample isolation and visibility in `allows_attention`. Check these
masks on CPU and compare packed logits and gradients against individual
clean prefixes on CUDA in `tests/test_mixed_blocks.py`.
