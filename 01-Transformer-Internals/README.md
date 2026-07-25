# Transformer Internals

The pieces a transformer turns text into before a single attention head runs — starting with how raw characters become the token IDs a model actually consumes. Built from scratch, following the same input pipeline a real model does.

## Folders

| Folder | Covers |
|--------|--------|
| [Tokenization/](Tokenization/) | Turning text into token IDs. A tour of real-world tokenizers (tiktoken/GPT, BERT) and the word / character / subword tradeoff, plus a **Byte Pair Encoding tokenizer built from scratch** — the merge algorithm trained, encoding, and decoding. |
| [Positional-Encoding/](Positional-Encoding/) | Stamping each token with *where* it sits. **Sinusoidal positional encoding rediscovered from scratch** in plain NumPy — one runnable experiment per phase, from "attention is orderless" through the binary-odometer intuition, the §3.5 formula, the shift-is-a-rotation core, add-vs-concat, extrapolation, and **RoPE** (what modern LLMs actually use). |

## [Tokenization/](Tokenization/)

- [tokenization.ipynb](Tokenization/tokenization.ipynb) — overview of what tokenization is, the three granularities (word / character / subword), and where production tokenizers like tiktoken and BERT fit.
- [BPE-From-Scratch/](Tokenization/BPE-From-Scratch/) — Byte Pair Encoding implemented step by step: convert text to bytes, iteratively merge the most frequent adjacent pair, record the merges into a vocabulary, then encode and decode with it. Follows Sebastian Raschka's [BPE-from-scratch](https://sebastianraschka.com/blog/2025/bpe-from-scratch.html) writeup.

## [Positional-Encoding/](Positional-Encoding/)

Sinusoidal positional encoding rediscovered from first principles — nine phases, one runnable script each (`src/posenc/_00…_08`), plain NumPy + matplotlib with every multiplication visible, and 40 inline tests.

- [notes/README.md](Positional-Encoding/notes/README.md) — the narrative arc, phase by phase (the wound → the odometer → the formula → shift-is-a-rotation → RoPE).
- [notes/positional_encoding.md](Positional-Encoding/notes/positional_encoding.md) — terse build-log; [notes/positional_encoding.tex](Positional-Encoding/notes/positional_encoding.tex) holds the math.
- Each phase writes a plot (`phase0_…png` … `phase8_rope.png`). **These result images are committed alongside the code as a showcase — you can see each idea's output without running anything, and they double as a visual reference for learning.**

## Notes

- Notebooks install and import their own dependencies, so they run independently.
- The BPE notebook trains on a text corpus and writes the learned merges and vocabulary locally on first run; those inputs and outputs are generated artifacts and stay out of the repo.
- The Positional-Encoding phase plots are an exception: they are kept in the repo on purpose, as showcase/learning artifacts.

*More topics (embeddings, attention) will be added as the material grows.*
