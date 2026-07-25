"""
Phase 2 — The real sinusoidal encoding from "Attention Is All You Need" §3.5.

THE WHY:
Phase 1 left us with the binary odometer and its smooth twin, cos(pi*p / 2**b) —
a geometric ladder of frequencies. The paper writes the same idea with two
cosmetic changes: (1) it spreads the ladder over base 10000 instead of base 2 so
the slowest wheel turns over ~10000*2pi positions, and (2) it pairs a SINE with
each COSINE at the same frequency. The formula is literally just "the odometer,
smoothed, with a sin/cos pair per wheel":

    PE(pos, 2i)   = sin( pos / 10000^(2i/d) )
    PE(pos, 2i+1) = cos( pos / 10000^(2i/d) )

The only craft in this phase is computing 10000^(2i/d) WITHOUT stepping on the
two classic landmines (integer division and overflow), and then proving the fast
vectorized version equals a slow literal double loop element-for-element so you
trust it.

Run me:
    python src/posenc/_02_sinusoidal.py
"""

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# The frequency ladder — the heart of the whole scheme
# ---------------------------------------------------------------------------
def div_terms(d_model, n=10000.0):
    """Return the d/2 angular frequencies 1 / n^(2i/d), the STABLE way.

    There are two ways to write this number and only one is safe:

      naive : freq_i = 1.0 / (n ** (2*i / d))          # power form
      stable: freq_i = exp( -(2*i/d) * log(n) )        # exp-of-log form

    They are algebraically identical (a^x = exp(x*log a)). We use the exp form
    because it never materializes the large intermediate n**(...) and degrades
    gracefully; it's the idiom every reference implementation uses.

    BUG TO FLAG #1 — INTEGER DIVISION. If you write `2*i / d` in a language where
    that is integer division (or with numpy integer arrays), the exponent
    collapses to 0 for every i with 2*i < d, so EVERY frequency becomes
    n**0 = 1. The whole ladder flattens to a single frequency and the encoding
    is garbage. The fix is to keep the exponent in floating point. We build it
    from `np.arange(0, d, 2)` (a float-able integer array) divided by float d.
    """
    if d_model % 2 != 0:
        # BUG TO FLAG #3 — ODD d_model. The sin/cos pairing needs an even width;
        # an odd d leaves one dangling dimension with no partner. The paper uses
        # even d. We refuse rather than silently truncate.
        raise ValueError(f"d_model must be even for sin/cos pairing, got {d_model}")
    # arange(0, d, 2) == [0, 2, 4, ..., d-2] == the values "2i". Float division
    # by d keeps the exponent continuous; the minus sign turns the power into a
    # frequency (large i -> small frequency -> long wavelength).
    exponent = np.arange(0, d_model, 2, dtype=float) / d_model
    return np.exp(-exponent * np.log(n))               # exp-of-log: stable form


def positional_encoding(seq_len, d_model, n=10000.0):
    """The (seq_len, d_model) sinusoidal matrix — vectorized and stable.

    WHY EVEN/ODD INDICES SHARE A FREQUENCY: dimensions 2i and 2i+1 use the *same*
    div_term. Together they hold (sin(theta), cos(theta)) for theta = pos*freq_i
    — i.e. a single point on a circle of that frequency. We don't waste two
    independent dimensions on two frequencies; we spend them on the two
    coordinates of ONE rotating clock hand. That pairing is precisely what makes
    a shift in `pos` act as a *rotation* in Phase 5. sin alone (no cos partner)
    could not encode the hand's full angle unambiguously.
    """
    freqs = div_terms(d_model, n)                      # (d/2,)
    pos = np.arange(seq_len, dtype=float)[:, None]     # (L, 1)
    angles = pos * freqs[None, :]                       # (L, d/2): theta = pos*freq

    PE = np.empty((seq_len, d_model))
    PE[:, 0::2] = np.sin(angles)                        # even cols 0,2,4,... = sin
    PE[:, 1::2] = np.cos(angles)                        # odd  cols 1,3,5,... = cos
    return PE


# ---------------------------------------------------------------------------
# Reference + buggy variants, used only to PROVE / EXPOSE things
# ---------------------------------------------------------------------------
def positional_encoding_loop(seq_len, d_model, n=10000.0):
    """Dead-literal double loop straight from the formula — our ground truth.

    No vectorization, no cleverness. If the fast version disagrees with this even
    at the 1e-12 level, the fast version is wrong. This is the assert that earns
    your trust in `positional_encoding`.
    """
    PE = np.zeros((seq_len, d_model))
    for pos in range(seq_len):
        for i in range(d_model // 2):
            denom = n ** (2 * i / d_model)             # 2*i/d in FLOAT on purpose
            PE[pos, 2 * i] = np.sin(pos / denom)
            PE[pos, 2 * i + 1] = np.cos(pos / denom)
    return PE


def positional_encoding_intbug(seq_len, d_model, n=10000.0):
    """The INTEGER-DIVISION trap, on purpose, so we can watch it collapse.

    `(2 * i) // d_model` is 0 whenever 2*i < d (i.e. almost always), so denom=1
    and every low dimension gets frequency 1. The ladder flattens; columns become
    near-duplicates. We plot this next to the correct version to make the bug
    visible, not just describe it.
    """
    PE = np.zeros((seq_len, d_model))
    for pos in range(seq_len):
        for i in range(d_model // 2):
            denom = n ** ((2 * i) // d_model)          # // = integer division BUG
            PE[pos, 2 * i] = np.sin(pos / denom)
            PE[pos, 2 * i + 1] = np.cos(pos / denom)
    return PE


def main():
    L, d = 50, 32

    PE = positional_encoding(L, d)
    PE_loop = positional_encoding_loop(L, d)
    PE_intbug = positional_encoding_intbug(L, d)

    # ---- FALSIFIABLE CHECK #1: fast == literal loop, element for element ------
    max_err = np.abs(PE - PE_loop).max()
    assert max_err < 1e-12, f"vectorized form disagrees with the loop ({max_err})"

    # ---- FALSIFIABLE CHECK #2: each sin/cos pair lies on the unit circle ------
    # sin^2 + cos^2 = 1 for every (pos, frequency) pair. If even/odd did NOT
    # share a frequency, this identity would break. It's the pairing, proven.
    pair_norm = PE[:, 0::2] ** 2 + PE[:, 1::2] ** 2
    assert np.allclose(pair_norm, 1.0), "sin/cos pairs are not unit-norm!"

    # ---- FALSIFIABLE CHECK #3: position 0 is all sin(0)=0 / cos(0)=1 ----------
    assert np.allclose(PE[0, 0::2], 0.0) and np.allclose(PE[0, 1::2], 1.0)

    # ---- Expose the integer-division collapse numerically --------------------
    correct_freqs = div_terms(d)
    distinct_correct = len(np.unique(np.round(correct_freqs, 10)))
    # the buggy ladder is flat: collapse all to (almost) one frequency
    intbug_cols_unique = len(np.unique(np.round(PE_intbug[1], 6)))
    print(f"vectorized vs literal loop: max abs error = {max_err:.2e}  (match)")
    print(f"sin/cos pairs unit-norm: {np.allclose(pair_norm, 1.0)}")
    print(f"correct ladder has {distinct_correct}/{d//2} distinct frequencies")
    print(f"integer-bug encoding row collapses to {intbug_cols_unique} distinct "
          f"values (ladder flattened)")
    print(f"slowest wavelength ~ {2*np.pi/correct_freqs[-1]:.0f} positions "
          f"(~10000*2pi), fastest ~ {2*np.pi/correct_freqs[0]:.2f}")

    # ---- VISUALIZATION --------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)

    # (1) the frequency ladder: a straight line on a log axis == geometric
    ax[0].semilogy(correct_freqs, "o-", label="correct (float exp)")
    ax[0].semilogy(np.full_like(correct_freqs, 1.0), "x--",
                   label="integer-bug (all -> 1)")
    ax[0].set_title("frequency ladder 1/10000^(2i/d)\nstraight log line = geometric")
    ax[0].set_xlabel("pair index i"); ax[0].set_ylabel("frequency (log)")
    ax[0].legend(fontsize=8)

    # (2) the correct encoding
    #fast→slow ladder
    im1 = ax[1].imshow(PE, cmap="RdBu", aspect="auto", vmin=-1, vmax=1)
    ax[1].set_title("correct PE\n(stable exp-of-log)")
    ax[1].set_xlabel("dimension"); ax[1].set_ylabel("position")
    fig.colorbar(im1, ax=ax[1], fraction=0.046)

    # (3) the integer-division bug: low dims collapse into repeated stripes
    im2 = ax[2].imshow(PE_intbug, cmap="RdBu", aspect="auto", vmin=-1, vmax=1)
    ax[2].set_title("integer-division BUG\nladder flattened -> duplicate columns")
    ax[2].set_xlabel("dimension"); ax[2].set_ylabel("position")
    fig.colorbar(im2, ax=ax[2], fraction=0.046)

    fig.suptitle("Phase 2: §3.5 implemented stably, proven == literal loop")
    fig.savefig("phase2_sinusoidal.png", dpi=120)
    print("saved phase2_sinusoidal.png")
    plt.show()


if __name__ == "__main__":
    main()
