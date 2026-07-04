# Neural Networks

Foundations of neural networks, built up from activation-function math to full digit classifiers trained from scratch.

| Notebook | Covers |
|----------|--------|
| [01-nn-fundamentals.ipynb](01-nn-fundamentals.ipynb) | The perceptron and activation functions (sigmoid, tanh, ReLU, leaky ReLU, softmax) with derivations and plots; a **multi-layer perceptron built and trained in pure NumPy on Fashion-MNIST** (forward/backward pass, gradient checking, mini-batch training, accuracy curves, and prediction visualizations); backpropagation walked through step by step; and the **problems with gradient descent** — vanishing gradients, dying ReLU, exploding gradients (with proofs and a demo) plus the fixes (He init, BatchNorm, gradient clipping, residual connections). |
| [02-mnist.ipynb](02-mnist.ipynb) | Handwritten digit recognition on MNIST — a from-scratch **NumPy** implementation alongside a **PyTorch** implementation, with visualizations of the data and predictions. |

## Notes

- Each notebook installs and imports its own dependencies, so they can be run independently.
- Tests are inline: cells define `test_*` functions that assert correctness and print `PASS`, so you can verify each concept as you go.
- MNIST data is cached under [data/MNIST/raw/](data/) after the first run; Fashion-MNIST downloads to `~/.cache/fashion-mnist`.
- Reference: [samitmohan/week1day1_1_content](https://github.com/samitmohan/week1day1_1_content/blob/master/main.md).
