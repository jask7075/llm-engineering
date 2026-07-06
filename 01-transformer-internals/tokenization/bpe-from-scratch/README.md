# BPE from Scratch

Byte Pair Encoding — the subword tokenizer behind GPT-2/3/4 and Llama — built from the ground up in [bpe-from-scratch.ipynb](bpe-from-scratch.ipynb), no tokenizer library.

## The idea

BPE turns text into integer token IDs by learning a vocabulary of frequent subwords:

1. Start from the raw bytes of the text (256 base tokens).
2. Find the most frequent adjacent pair and merge it into a new token, recording the merge.
3. Repeat until the vocabulary reaches the target size (a hyperparameter).

Encoding replays the learned merges on new text; decoding reverses them to recover the original string.

## Notes

- The notebook trains on a text corpus and writes the learned merges and vocabulary locally on first run; both are generated artifacts and stay out of the repo.
- Reference: Sebastian Raschka, [Byte Pair Encoding (BPE) From Scratch](https://sebastianraschka.com/blog/2025/bpe-from-scratch.html). BPE was originally a 1994 data-compression algorithm (Philip Gage).
