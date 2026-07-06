# LLM Engineering

A ground-up journey into how large language models work — built one concept at a time, in runnable notebooks with inline tests and visualizations. Each topic is implemented from scratch (usually NumPy first, then PyTorch) so the math is never a black box.

## Sections

### [00-foundations/](00-foundations/)

The building blocks every neural network — and therefore every LLM — stands on.

| Folder | Covers |
|--------|--------|
| [neural-networks/](00-foundations/neural-networks/) | Perceptrons and activation functions, a multi-layer perceptron trained from scratch in NumPy (Fashion-MNIST), backpropagation, and the problems with gradient descent (vanishing / dying ReLU / exploding gradients + fixes). Plus a dedicated MNIST digit classifier in both NumPy and PyTorch. |
| [optimization/](00-foundations/optimization/) | How models actually learn: gradient descent → SGD → momentum → learning-rate schedulers, with Adam/RMSProp references. |

### [01-transformer-internals/](01-transformer-internals/)

The input pipeline of a transformer — everything that happens to text *before* attention runs.

| Folder | Covers |
|--------|--------|
| [tokenization/](01-transformer-internals/tokenization/) | Turning text into token IDs: a tour of real tokenizers (tiktoken/GPT, BERT) and the word/character/subword tradeoff, plus a **Byte Pair Encoding tokenizer built from scratch**. |

## Conventions

- **Learn by building** — concepts are implemented from first principles before reaching for a framework.
- **Inline tests** — cells define `test_*` functions that assert correctness and print `PASS`, so each idea is verified as you read.
- **Self-contained notebooks** — each installs and imports its own dependencies, so notebooks run independently in any order.

*More sections will be added as the material grows.*
