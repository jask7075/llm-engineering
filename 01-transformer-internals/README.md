# Transformer Internals

The pieces a transformer turns text into before a single attention head runs — starting with how raw characters become the token IDs a model actually consumes. Built from scratch, following the same input pipeline a real model does.

## Folders

| Folder | Covers |
|--------|--------|
| [tokenization/](tokenization/) | Turning text into token IDs. A tour of real-world tokenizers (tiktoken/GPT, BERT) and the word / character / subword tradeoff, plus a **Byte Pair Encoding tokenizer built from scratch** — the merge algorithm trained, encoding, and decoding. |

## [tokenization/](tokenization/)

- [tokenization.ipynb](tokenization/tokenization.ipynb) — overview of what tokenization is, the three granularities (word / character / subword), and where production tokenizers like tiktoken and BERT fit.
- [bpe-from-scratch/](tokenization/bpe-from-scratch/) — Byte Pair Encoding implemented step by step: convert text to bytes, iteratively merge the most frequent adjacent pair, record the merges into a vocabulary, then encode and decode with it. Follows Sebastian Raschka's [BPE-from-scratch](https://sebastianraschka.com/blog/2025/bpe-from-scratch.html) writeup.

## Notes

- Notebooks install and import their own dependencies, so they run independently.
- The BPE notebook trains on a text corpus and writes the learned merges and vocabulary locally on first run; those inputs and outputs are generated artifacts and stay out of the repo.

*More topics (embeddings, positional encoding, attention) will be added as the material grows.*
