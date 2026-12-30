# Training objectives

Both objectives accept a clean `PackedBatch`, wrap the same
`LanguageModel` and return a summed loss. Keep the inputs intact so the
same batch can be scored by either objective. Eager objectives transfer CPU
inputs to the model device. With CUDA graphs the training step stages
AR inputs in fixed-size device buffers before replay.
`NextTokenPrediction` scores each shifted target including EOS. Use it for
validation regardless of the training objective.

## Positions and visibility

Build one FlexAttention `BlockMask` per batch on the training device.
Pass `positions_in_sample` and `attention_mask` explicitly to the model.
Positions count from zero in each sample. Packed indices address the
concatenated input and are used for attention visibility and the LM head.

`build_next_token_positions_and_attention_mask` derives each token's
sample start from `PackedBatch.sample_offsets`. Subtract that start from
the token index for RoPE. Allow keys from the start through the query.
Pass the known token count to `repeat_interleave` to avoid synchronizing
with the GPU for the output length.

## Masked block denoising

`MaskedBlockDenoising.forward` constructs the blocks on CPU after the loader
yields the clean batch. Seed a fresh generator with `objective.noise_seed`
plus the zero-based batch index. Draw a width uniformly per sample. Width 1
keeps the shifted inputs and scores every target with weight one.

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
only the selected hidden states through the shared LM head. Select the
hidden state indices, target IDs and weights in the same order. All three
are local to this objective. Keep them out of the data pipeline.

## Block attention

`pack_mixed_blocks` packs three blocks as [A, B, A′, B′, C′]. B′ sees
clean A and noisy B′. The first position of both A and A′ is BOS or the
carry token. Keep those copies separate so A′ cannot read clean answers
through BOS. RoPE positions coincide for clean and noisy copies.

`pack_mixed_blocks` starts each clean or corrupted copy at position zero.
Use the position within the sample to find the clean prefix length and the
packed index to find the current block. `build_block_denoising_attention_mask`
allows attention to both ranges. Check the visibility rules on CPU and
compare packed logits and gradients against individual clean
prefixes on CUDA in `tests/test_mixed_blocks.py`.
