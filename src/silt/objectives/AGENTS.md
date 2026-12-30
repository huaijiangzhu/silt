# Training objectives

Both objectives wrap the same `LanguageModel` and return a summed loss.
`NextTokenPrediction` scores each shifted target including EOS. Use it for
validation regardless of the training objective.

## Positions and visibility

Build one FlexAttention `BlockMask` per batch on the training device.
Pass `rope_positions` and `attention_mask` explicitly to the model.

`build_next_token_positions_and_attention_mask` derives each token's
sample start from `PackedBatch.sample_offsets`. Subtract that start from
the token index for RoPE. Allow keys from the start through the query.
Pass the known token count to `repeat_interleave` to avoid synchronizing
with the GPU for the output length.

## Masked block denoising

`build_denoising_batch` consumes a clean `PackedBatch` in the CPU loader.
Seed its generator with `objective.noise_seed` plus the batch index. Draw a
width uniformly per sample. Width 1 keeps the shifted inputs and scores
every target with weight one.

For wider blocks, draw an independent time t uniformly in (0, 1] per block.
Mask each real target independently with probability t. Let L count eligible
targets in a block and K count those actually masked. Exclude the conditioning
token and padding from both counts. Include EOS when present.

Give each selected target weight `(L + 1) / K`. Under this sampling rule K
is uniform from 0 through L. For K > 0 the weight is the conditional mean
of `1/t` given the mask. This preserves the expected loss as long as the
model observes the mask without receiving t. Keep zero-mask blocks with
zero loss. Divide the batch sum once by the original target count.

`MaskedBlockDenoising` owns the input-only mask embedding. Replace
`MASK_ID` with that vector before applying the Transformer. Keep it out of
the tokenizer, output vocabulary and language model checkpoint. Project
only the hidden states selected by `supervised_token_indices` through the
shared LM head. Keep this one-dimensional index tensor aligned with
`target_ids` and `loss_weights`.

## Block attention

`pack_mixed_blocks` packs three blocks as [A, B, A′, B′, C′]. B′ sees
clean A and noisy B′. The first position of both A and A′ is BOS or the
carry token. Keep those copies separate so A′ cannot read clean answers
through BOS. RoPE positions coincide for clean and noisy copies.

`pack_mixed_blocks` prepares the positions and two visible ranges per
query in the CPU worker. `build_block_denoising_attention_mask` uses those
ranges to allow the clean prefix and the current block. Check the visibility rules
on CPU and compare packed logits and gradients against individual clean
prefixes on CUDA in `tests/test_mixed_blocks.py`.
