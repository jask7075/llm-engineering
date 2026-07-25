# LLM Engineering

A ground-up journey into how large language models work — built one concept at a time, in runnable notebooks with inline tests and visualizations. Each topic is implemented from scratch (usually NumPy first, then PyTorch) so the math is never a black box.

## Sections

### [00-Foundations/](00-Foundations/)

The building blocks every neural network — and therefore every LLM — stands on.

| Folder | Covers |
|--------|--------|
| [Neural-Networks/](00-Foundations/Neural-Networks/) | Perceptrons and activation functions, a multi-layer perceptron trained from scratch in NumPy (Fashion-MNIST), backpropagation, and the problems with gradient descent (vanishing / dying ReLU / exploding gradients + fixes). Plus a dedicated MNIST digit classifier in both NumPy and PyTorch. |
| [Optimization/](00-Foundations/Optimization/) | How models actually learn: gradient descent → SGD → momentum → learning-rate schedulers, with Adam/RMSProp references. |

### [01-Transformer-Internals/](01-Transformer-Internals/)

The input pipeline of a transformer — everything that happens to text *before* attention runs.

| Folder | Covers |
|--------|--------|
| [Tokenization/](01-Transformer-Internals/Tokenization/) | Turning text into token IDs: a tour of real tokenizers (tiktoken/GPT, BERT) and the word/character/subword tradeoff, plus a **Byte Pair Encoding tokenizer built from scratch**. |
| [Positional-Encoding/](01-Transformer-Internals/Positional-Encoding/) | Stamping each token with *where* it sits: **sinusoidal positional encoding rediscovered from scratch** in NumPy over nine phases — the binary-odometer intuition, the shift-is-a-rotation core, add-vs-concat, extrapolation, and **RoPE**. Every phase's result plot is committed as a visual showcase. |

## Conventions

- **Learn by building** — concepts are implemented from first principles before reaching for a framework.
- **Inline tests** — cells define `test_*` functions that assert correctness and print `PASS`, so each idea is verified as you read.
- **Self-contained notebooks** — each installs and imports its own dependencies, so notebooks run independently in any order.
- **Results committed as a showcase** — where a topic produces plots or figures (e.g. Positional-Encoding), the rendered outputs are kept in the repo on purpose, so each idea can be seen at a glance and used as a visual reference for learning.

*More sections will be added as the material grows.*
