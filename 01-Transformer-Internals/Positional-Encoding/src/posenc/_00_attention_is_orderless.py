"""
Phase 0 — Prove the wound exists: bare self-attention is order-blind.

THE WHY:
Self-attention computes, for every token, a softmax-weighted average of all the
other tokens' value vectors. A weighted average doesn't care which slot a thing
sat in -- only *which things* were in the bag and how similar they are. So
attention treats a sentence the way a shopping cart treats groceries: it knows
WHAT is in the cart, never the ORDER they were dropped in. The formal name for
this is *permutation equivariance*: shuffle the input rows and the output rows
come out shuffled the same way -- same vectors, new addresses, zero new
information. The punchline we want to FEEL: "dog bites man" and "man bites dog"
land as the identical SET of output vectors, so attention literally cannot tell
them apart. That blindness is the wound positional encoding will later heal.

Run me:
    python src/posenc/_00_attention_is_orderless.py
    # or, after `pip install -e .`:
    python -m posenc._00_attention_is_orderless
"""

import numpy as np
import matplotlib.pyplot as plt


def softmax(x, axis=-1):
    """Row-wise softmax, done the numerically safe way.

    We subtract the max before exponentiating. Not cosmetic: exp() of a large
    positive score overflows to inf, and inf/inf = nan. Shifting every row so
    its largest entry is 0 leaves the result identical (softmax is invariant to
    an additive constant) but keeps every exp() in [0, 1]. This is the same
    'work in the log/exp domain to stay finite' trick we'll need again in
    Phase 2 for the 10000^(2i/d) term.
    """
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def attention(X, Wq, Wk, Wv):
    """One head of self-attention: softmax(Q Kᵀ / √d) V.

    X is (seq_len, d_model): one row per token. Q, K, V are linear *projections*
    of those same rows. The crucial structural fact lives here: every operation
    below is row-wise or a similarity between rows. Nowhere does the code read a
    token's index. There is no 'this is token #3' anywhere -- which is exactly
    why order cannot leak in.
    """
    Q = X @ Wq                              # (seq_len, d_k) -- queries, per token
    K = X @ Wk                              # (seq_len, d_k) -- keys, per token
    V = X @ Wv                              # (seq_len, d_v) -- values, per token

    # scores[i, j] = how much token i attends to token j. Pure content
    # similarity (a dot product); the row index i carries no positional meaning.
    scores = (Q @ K.T) / np.sqrt(Q.shape[-1])

    A = softmax(scores, axis=-1)            # each row sums to 1: a mixing recipe
    return A @ V                            # weighted average of value rows


def permutation_matrix(perm):
    """Build the P such that (P @ X) reorders X's rows by `perm`.

    Having P as an explicit matrix lets us state the claim algebraically:
    attention(P @ X) == P @ attention(X). Reordering the input is identical to
    reordering the output -- that equation *is* order-blindness.
    """
    n = len(perm)
    P = np.zeros((n, n))
    P[np.arange(n), perm] = 1.0
    return P


def main():
    rng = np.random.default_rng(0)          # fixed seed -> deterministic demo

    seq_len, d_model = 4, 8
    # Four toy "token embeddings". Pretend these stand for [the, dog, bites, man].
    X = rng.standard_normal((seq_len, d_model))

    # Fixed projection weights. Same weights for both runs -- we are changing
    # ONLY the token order, nothing about the model.
    Wq = rng.standard_normal((d_model, d_model))
    Wk = rng.standard_normal((d_model, d_model))
    Wv = rng.standard_normal((d_model, d_model))

    out = attention(X, Wq, Wk, Wv)

    # Now scramble the sentence: a non-trivial reordering of the four tokens.
    perm = np.array([2, 0, 3, 1])           # new order pulls rows 2,0,3,1 to top
    P = permutation_matrix(perm)
    X_perm = X[perm]                         # == P @ X
    out_perm = attention(X_perm, Wq, Wk, Wv)

    # ---- THE FALSIFIABLE CHECK -------------------------------------------
    # If attention secretly knew about order, scrambling the input would warp
    # the output's CONTENT, not merely relabel its rows. Then out_perm would
    # differ from a plain reshuffle of `out`. This assert would fire. It won't.
    assert np.allclose(out_perm, out[perm]), "attention leaked positional info!"

    # And confirm the scramble really did *something* (rows moved), so the test
    # above isn't passing trivially because nothing changed.
    assert not np.allclose(out_perm, out), "permutation was a no-op; pick another"

    # The set of output vectors is byte-for-byte the same, just reordered:
    same_set = np.allclose(np.sort(out, axis=0), np.sort(out_perm, axis=0))
    print(f"output rows are merely permuted: {np.allclose(out_perm, out[perm])}")
    print(f"output vectors form the identical SET: {same_set}")
    print("=> 'dog bites man' and 'man bites dog' are indistinguishable here.")

    # ---- VISUALIZATION ----------------------------------------------------
    # Three heatmaps make the equivariance impossible to miss: the middle panel
    # (attention on the scrambled sentence) is exactly the left panel with its
    # rows shuffled -- and the right panel (their difference after un-shuffling)
    # is flat zero.
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
    vmin, vmax = out.min(), out.max()

    axes[0].imshow(out, vmin=vmin, vmax=vmax, cmap="viridis", aspect="auto")
    axes[0].set_title("attention(X)\noriginal order")

    axes[1].imshow(out_perm, vmin=vmin, vmax=vmax, cmap="viridis", aspect="auto")
    axes[1].set_title("attention(scrambled X)\n= same rows, reordered")

    diff = out_perm - out[perm]
    im = axes[2].imshow(diff, cmap="coolwarm", aspect="auto")
    axes[2].set_title("attention(scrambled) − reshuffle(original)\n≈ 0 everywhere")

    for ax in axes:
        ax.set_xlabel("feature dim")
        ax.set_ylabel("token row")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    fig.suptitle("Phase 0: bare attention is a SET operation (order-blind)")

    out_path = "phase0_attention_is_orderless.png"
    fig.savefig(out_path, dpi=120)
    print(f"saved {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
