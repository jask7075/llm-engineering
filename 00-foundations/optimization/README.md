# Optimization

How models actually learn — the algorithms that minimize a loss function by iteratively updating parameters. Builds from plain gradient descent up through the tricks that make training fast and stable.

| Folder | Contents |
|--------|----------|
| [gradient-descent/](gradient-descent/) | Gradient descent and its variants, from a 1-D toy problem to the optimizers used in practice (see below). |
| [classical-methods/](classical-methods/) | Placeholder for non-gradient / classical optimization methods. |

## [gradient-descent.ipynb](gradient-descent/gradient-descent.ipynb)

A single notebook that grows one idea at a time:

- **Gradient descent** — minimizing $y = x^2$, watching $x$ converge to 0 along the negative gradient.
- **Multivariate GD** — updating several parameters at once (manual tensor updates and `nn.Linear` + `optim.SGD`).
- **Stochastic Gradient Descent (SGD)** — mini-batch updates with a noisy 2-D loss landscape and trajectory plots.
- **Learning rate** — why the step size matters, with an exponential-decay example on a live optimizer.
- **Momentum** — adding a velocity term ($v \leftarrow \beta v + \nabla\mathcal{L}$) to accelerate and damp oscillations; demoed racing plain GD on a ravine.
- **Adam / RMSProp** — links to standalone implementations ([Adam](https://github.com/jask7075/TensorTonic-Solutions/tree/main/adam-optimizer), [RMSProp](https://github.com/jask7075/TensorTonic-Solutions/tree/main/rmsprop-optimizer)).
- **Learning-rate schedulers** — exponential, step, square-root, and cosine-annealing schedules compared on one plot.

## Notes

- Tests are inline: cells define `test_*` functions that assert correctness and print `PASS`, so each concept is verified as you go.
- The notebook installs and imports its own dependencies (`torch`, `matplotlib`, `numpy`), so it runs standalone.
- Reference: [samitmohan/week1day1_1_content](https://github.com/samitmohan/week1day1_1_content/blob/master/main.md).
