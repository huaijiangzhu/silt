# Tokenizers

Fit BPE on training documents only. Preserve the original text through
encode, decode and a save/load round trip. Test unseen graphemes, combining
marks and multi-code-point emoji as well as ordinary text.

Run `silt-train-tokenizer --source essay --out tokenizers/silt-v1` to fit
the [tokenizer preset](../../../configs/tokenizer.json). Select another preset
with `--config`. Set `--data`, `--version` and `--source` as for model training.
The output directory must be new. Keep it private. It contains the following files.

- `tokenizer.json` contains the standalone vocabulary and ranked merges.
- `config.json` stores the tokenizer settings and split policy.
- `metadata.json` records the dataset path, snapshot, selected sources, per-source
  training counts and actual vocabulary size.

Each selected training row contributes once, including duplicate rows. The model
mixture and frequency downsampling apply only to model training. To reproduce
the same holdout, pin the same snapshot, source selection and split policy in
both commands. When reusing a tokenizer across datasets or splits, check for
overlap with the new evaluation texts. The model loader only reads `tokenizer.json`.
Each model run saves its own copy for generation.

The tokenizer section of the fitting preset sets the vocabulary budget.

```json
{
  "tokenizer": {
    "type": "unicode_bpe",
    "vocab_size": 4096,
    "character_coverage": 0.99,
    "preserve_emoji": true
  }
}
```

Silt counts Unicode grapheme clusters in training documents and keeps the most
frequent ones until they cover 99% of occurrences. With `preserve_emoji` enabled,
append every remaining training emoji grapheme to the alphabet before learning
merges. This keeps the original alphabet IDs and spends merge slots on emoji.
Omitting the flag or setting it to `false` restores frequency-only selection.
Unseen emoji and other excluded clusters use their exact UTF-8 bytes. Text
keeps its case, whitespace, punctuation and original Unicode representation.

The budget includes four special IDs, 256 byte IDs, the retained alphabet and
learned merges. Raise the cap or lower coverage if the base vocabulary cannot
fit. Training stops at the vocabulary cap or when no pair occurs twice.
Model dimensions use the actual vocabulary size.

Learn pairs within runs of Han, Latin, decimal digits or punctuation. A Latin
run can include one leading ASCII space. Keep other whitespace, emoji,
fallback bytes and special tokens separate. Never learn pairs across documents.

Apply these boundaries during fitting. Encoding replays the saved merge order.
Generation loads Unicode BPE from `tokenizer.json`, masks invalid byte sequences
and leaves room to finish each UTF-8 scalar.

Token counts change with tokenization. Compare runs on the same held-out
documents using a common denominator such as bits per UTF-8 byte. Token-level
perplexity alone cannot compare different vocabularies.

To save or load the tokenizer independently, use the functions in
`silt.tokenizers`.

```python
from silt.tokenizers import load_tokenizer, save_tokenizer

save_tokenizer(tokenizer, path)
tokenizer = load_tokenizer(path)
```
