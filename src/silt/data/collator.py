"""Assemble model inputs from a batch of selected samples."""

from collections.abc import Mapping, Sequence

import torch

from silt.data.packing import PackedBatch, build_sequence_packing


def build_next_token_batch(
    samples_by_source: Mapping[str, Sequence[torch.Tensor]],
) -> PackedBatch:
    """Pair each input token with the next token in the same sample.

    [BOS, a, b, EOS] gives inputs [BOS, a, b] and targets [a, b, EOS].
    Positions start at zero in each sample. Attention stays within the sample.
    The batch records how many targets each source contributed, including EOS.
    """
    inputs = []
    targets = []
    lengths = []
    tokens_by_source = {}
    for source, samples in samples_by_source.items():
        count = 0
        for sample in samples:
            inputs.append(sample[:-1])
            targets.append(sample[1:])
            num_targets = len(sample) - 1
            lengths.append(num_targets)
            count += num_targets
        if count:
            tokens_by_source[source] = count

    return PackedBatch(
        input_ids=torch.cat(inputs),
        target_ids=torch.cat(targets),
        packing=build_sequence_packing(torch.tensor(lengths, dtype=torch.long)),
        tokens_by_source=tokens_by_source,
    )
