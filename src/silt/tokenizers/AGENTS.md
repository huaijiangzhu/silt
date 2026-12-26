# Tokenizers

Fit BPE on training documents only. Preserve the original text through
encode, decode and a save/load round trip. Test unseen graphemes, combining
marks and multi-code-point emoji as well as ordinary text.

The supplied JSON presets use this tokenizer setting.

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

Apply these boundaries only during fitting. Encoding replays the saved merges
so existing checkpoints can still use tokens that cross these boundaries.

Generation restores the alphabet and ordered merges from the run. It masks
invalid byte sequences and leaves room to finish each UTF-8 scalar. For the
original character baseline, set `"tokenizer": {"type": "character"}` or omit
the field. This baseline uses the shared alphabet of all selected documents.
Existing character checkpoints still load.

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
