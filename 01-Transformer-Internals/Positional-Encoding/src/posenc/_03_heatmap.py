"""
Phase 3 — The famous heatmap: see the frequency ladder with your eyes.

THE WHY:
We've trusted the §3.5 matrix algebraically; now we LOOK at it. Plot positions
down the rows and dimensions across the columns and the whole scheme turns into a
picture you can't unsee: the left edge (low dimensions) is a fine barcode of fast
stripes, and as you move right the stripes stretch into slow, lazy gradients.
That is the geometric wavelength ladder made visual — the exact same fast→slow
"rate ladder" we printed as binary flip-counts in Phase 1, only now the hard 0/1
bits are smooth waves. To nail the tie-back we THRESHOLD the heatmap (take the
sign of each wave): the odometer reappears — sign(sin) is a square wave, i.e. a
bit that ticks at that dimension's frequency. The famous heatmap and the binary
counter are the same object in two costumes.

Run me:
    python src/posenc/_03_heatmap.py
"""

import numpy as np
import matplotlib.pyplot as plt

# Work both as a package module (`python -m posenc._03_heatmap`) and as a bare
# script (`python src/posenc/_03_heatmap.py`); the latter has no package context,
# so the relative import falls back to a flat one (src/posenc is on sys.path[0]).
try:
    from ._02_sinusoidal import positional_encoding, div_terms
    from ._01_naive_attempts import binary_counter, flips_per_bit
except ImportError:
    from _02_sinusoidal import positional_encoding, div_terms
    from _01_naive_attempts import binary_counter, flips_per_bit


def zero_crossings(column):
    """Count sign changes down a column == how fast that dimension oscillates.

    This is the sinusoidal analogue of Phase 1's `flips_per_bit`. A fast (low)
    dimension crosses zero many times over the sequence; a slow (high) dimension
    barely crosses at all. Measuring it lets us turn "the stripes get wider" from
    a vibe into a falsifiable number.
    """
    c = column
    return int(np.sum(c[:-1] * c[1:] < 0))


def predicted_crossings(seq_len, freq):
    """Analytic zero-crossings of sin(freq * p) over p in [0, seq_len).

    sin completes one half-cycle (one crossing) every pi/freq in p, so over a span
    of length L it crosses ~ freq*L/pi times. If the heatmap's measured stripe
    rate didn't match this, our "dimension index == frequency" story would be a
    lie. It's the bridge between the picture and the formula.
    """
    return freq * seq_len / np.pi


def main():
    L, d = 128, 64
    PE = positional_encoding(L, d)
    freqs = div_terms(d)                       # (d/2,) frequency per sin/cos pair

    # ---- measure the ladder: crossings of each SIN column (even dims) ---------
    sin_cols = PE[:, 0::2]                      # column j uses frequency freqs[j]
    measured = np.array([zero_crossings(sin_cols[:, j]) for j in range(d // 2)])
    predicted = predicted_crossings(L, freqs)

    # ---- FALSIFIABLE CHECK #1: stripes get strictly slower with dimension -----
    # crossings must (weakly) decrease as we walk up the pair index, and the
    # fastest dim must out-oscillate the slowest by a lot. If a "high" dimension
    # oscillated as fast as a "low" one, the whole ladder claim is false.
    assert measured[0] > measured[-1], "fast/slow ladder not visible in crossings"
    assert np.all(np.diff(measured) <= 0), "crossings should be non-increasing"

    # ---- FALSIFIABLE CHECK #2: measured stripe rate matches the formula -------
    # the fastest dimension (freq=1) should cross ~ L/pi times; tolerate +-2 for
    # discretization. This is the picture agreeing with the math.
    assert abs(measured[0] - predicted[0]) <= 2, "stripe rate disagrees with freq"

    # ---- FALSIFIABLE CHECK #3: thresholding recovers an odometer-like ladder --
    # sign(sin) is a square wave; its flip-count must follow the SAME fast->slow
    # ordering as the raw crossings (the binary odometer hiding in the waves).
    sign_flips = flips_per_bit(np.sign(sin_cols))
    assert sign_flips[0] > sign_flips[-1], "thresholded waves lost the ladder"

    print(f"dim 0 (fast): measured {measured[0]} crossings, "
          f"predicted {predicted[0]:.1f}")
    print(f"dim {d//2-1} (slow): measured {measured[-1]} crossings, "
          f"predicted {predicted[-1]:.3f}")
    print(f"crossings non-increasing across dims: {np.all(np.diff(measured) <= 0)}")
    print("threshold the waves -> binary odometer reappears (sign = bit):")
    print(f"  sign-flip ladder (first 8 dims): {sign_flips[:8].tolist()}")

    # ---- VISUALIZATION: the famous heatmap + its binary alter ego -------------
    fig, ax = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)

    im0 = ax[0].imshow(PE, cmap="RdBu", aspect="auto", vmin=-1, vmax=1)
    ax[0].set_title("THE famous heatmap: sinusoidal PE\n"
                    "low dims = fast stripes, high dims = slow gradients")
    ax[0].set_xlabel("dimension  (low → high freq decreasing)")
    ax[0].set_ylabel("position")
    fig.colorbar(im0, ax=ax[0], fraction=0.046)

    # threshold: sign of each value. sin/cos waves -> hard squares == bits.
    ax[1].imshow(np.sign(PE), cmap="Greys", aspect="auto", interpolation="nearest")
    ax[1].set_title("sign(PE): threshold the waves\n→ the odometer reappears")
    ax[1].set_xlabel("dimension"); ax[1].set_ylabel("position")

    # the actual Phase-1 binary counter, same fast→slow ladder, for direct compare
    ax[2].imshow(binary_counter(L, max(1, int(np.ceil(np.log2(L))))),
                 cmap="Greys", aspect="auto", interpolation="nearest")
    ax[2].set_title("Phase-1 binary counter\n(same fast→slow rate ladder)")
    ax[2].set_xlabel("bit  (b=0 fast → high b slow)")
    ax[2].set_ylabel("position")

    fig.suptitle("Phase 3: the heatmap IS the binary odometer, smoothed")
    fig.savefig("phase3_heatmap.png", dpi=120)
    print("saved phase3_heatmap.png")
    plt.show()


if __name__ == "__main__":
    main()
