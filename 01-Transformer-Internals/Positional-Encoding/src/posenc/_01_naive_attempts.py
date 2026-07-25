"""
Phase 1 — Earn the sinusoid by killing the naive alternatives.

THE WHY:
In Phase 0 we found the wound: attention can't see order. The obvious fix is to
hand each token a number that says "I'm at slot p" and add it to the embedding.
The whole drama of Phase 1 is that every *simple* way of writing that number
breaks. Think of a car ODOMETER: a good position code should (1) stay in a sane
range no matter how far you drive, (2) mean the same thing on a short trip and a
long one, (3) make nearby positions look nearby, and (4) be compact. Raw counts,
normalized fractions, and one-hot flags each fail one of these. The odometer
itself shows the cure: its wheels turn at *geometric* rates — ones wheel every
click, tens wheel every 10, hundreds every 100 — so a handful of wheels name a
huge range with locality built in. The binary counter is that odometer in base
2, and sinusoids are its smooth, continuous twin. That is the keystone.

Run me:
    python src/posenc/_01_naive_attempts.py
"""

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Attempt 1 — raw integer position 0, 1, 2, ...
# ---------------------------------------------------------------------------
def integer_position(seq_len):
    """The most naive code: position p is just the number p.

    Fails on RANGE. Token embeddings live around unit scale (each component is
    O(1)). Add the integer p and by position 500 the 'position' term is ~500x
    bigger than the actual word meaning — it doesn't *inform* the embedding, it
    *bulldozes* it. The signal we care about drowns under the index.
    """
    return np.arange(seq_len, dtype=float)


# ---------------------------------------------------------------------------
# Attempt 2 — normalized position p / (L-1)  ->  [0, 1]
# ---------------------------------------------------------------------------
def normalized_position(seq_len):
    """Squash positions into [0, 1] so the range stays bounded.

    Fixes range, breaks MEANING. The code for an absolute slot now depends on
    the sentence length L: slot 5 is 5/9 ≈ 0.56 in a length-10 sentence but
    5/99 ≈ 0.05 in a length-100 one. 'The 5th word' has no stable address, and
    the gap between adjacent tokens (1/(L-1)) shrinks as sentences get longer —
    so the model can never learn a fixed notion of distance.

    BUG TO FLAG: dividing by L instead of (L-1) means the last position never
    reaches 1.0 (off-by-one on the endpoint); and L=1 makes (L-1)=0 a division
    by zero. We guard the latter.
    """
    if seq_len == 1:
        return np.zeros(1)
    return np.arange(seq_len, dtype=float) / (seq_len - 1)


# ---------------------------------------------------------------------------
# Attempt 3 — one-hot position
# ---------------------------------------------------------------------------
def one_hot_position(seq_len):
    """Give each position its own indicator dimension.

    Fixes range and stability, breaks SIZE and LOCALITY. The code is L-dimensional
    (a 2048-token context needs a 2048-wide block), and — fatally — every pair of
    distinct positions is *equidistant*: ‖e_i − e_j‖ = √2 for all i≠j. Position 4
    is exactly as 'far' from 5 as it is from 500. There is no notion of 'near',
    which is the one thing attention most needs from position.
    """
    return np.eye(seq_len)


def pairwise_distances(M):
    """Euclidean distance between every pair of rows — used to expose locality."""
    sq = np.sum((M[:, None, :] - M[None, :, :]) ** 2, axis=-1)
    return np.sqrt(np.maximum(sq, 0.0))


# ---------------------------------------------------------------------------
# Attempt 4 — the BINARY COUNTER (the keystone)
# ---------------------------------------------------------------------------
def binary_counter(seq_len, n_bits=None):
    """Write each position p as its binary digits, LSB in column 0.

    THIS is the idea that survives — restated as sinusoids in Phase 2. Watch the
    rate-of-flip LADDER: bit 0 flips every step, bit 1 every 2 steps, bit 2 every
    4, ... bit b every 2**b. Low bits give fine resolution, high bits give coarse
    global position. A handful of bits (B = ceil(log2 L)) names every position,
    AND nearby positions share most high bits, so 'near' is encoded for free.
    That is exactly the odometer: geometric wheel speeds, compact, with locality.

    BUG TO FLAG: do NOT reach for np.unpackbits — it only takes uint8 (caps you
    at 8 bits / 256 positions) and is BIG-endian (MSB first), which silently
    flips your ladder left-to-right. We build the bits explicitly with a shift so
    column index == bit index == flip-rate exponent. No ambiguity.
    """
    if n_bits is None:
        n_bits = max(1, int(np.ceil(np.log2(max(seq_len, 2)))))
    pos = np.arange(seq_len)[:, None]            # (L, 1) column of positions
    bit = np.arange(n_bits)[None, :]             # (1, B) bit indices 0..B-1
    # (pos >> b) & 1  ==  bit b of p.  Column b therefore flips every 2**b rows.
    return ((pos >> bit) & 1).astype(float)


def sinusoid_odometer(seq_len, n_bits):
    """The smooth twin of the binary counter, frequency-matched bit for bit.

    Binary bit b completes a full 0->1->0 cycle every 2**(b+1) steps. A cosine
    with that exact period is cos(pi * p / 2**b). Plot this next to the binary
    counter and the punchline is visual: same geometric frequency ladder, but the
    hard 0/1 edges become continuous waves. Phase 2 just swaps the base-2 ladder
    for the paper's base-10000 ladder.
    """
    pos = np.arange(seq_len)[:, None]
    b = np.arange(n_bits)[None, :]
    return np.cos(np.pi * pos / (2.0 ** b))


def flips_per_bit(counter):
    """Count how many times each bit column changes value over the sequence.

    The ladder claim is falsifiable: flip counts must roughly HALVE as the bit
    index climbs (bit b flips ~ L / 2**b times). If they didn't, the 'geometric
    rate' story — the whole reason this scales — would be wrong.
    """
    return (np.abs(np.diff(counter, axis=0)) > 0).sum(axis=0)


def main():
    L = 64                                       # positions 0..63
    B = 6                                         # 2**6 = 64 -> exactly 6 bits

    integer = integer_position(L)
    normed = normalized_position(L)
    onehot = one_hot_position(L)
    counter = binary_counter(L, B)
    smooth = sinusoid_odometer(L, B)

    # ---- FALSIFIABLE CHECKS (each would fire if the mental model were wrong) --

    # (1) Range: integer position dwarfs unit-scale embeddings as L grows.
    embed_scale = 1.0
    assert integer.max() > 50 * embed_scale, "expected integer pos to swamp signal"

    # (2) Stability: absolute slot 5 gets DIFFERENT codes at different lengths.
    code_L10 = normalized_position(10)[5]
    code_L100 = normalized_position(100)[5]
    assert not np.isclose(code_L10, code_L100), "normalized pos should be unstable"

    # (3) Locality: in one-hot, ALL distinct positions are equidistant (no 'near').
    D = pairwise_distances(onehot)
    off_diag = D[~np.eye(L, dtype=bool)]
    assert np.allclose(off_diag, np.sqrt(2)), "one-hot should have no locality"

    # (4) Ladder: binary flip counts must (strictly) decrease bit by bit.
    flips = flips_per_bit(counter)
    assert np.all(np.diff(flips) < 0), "flip-rate ladder is broken"

    print(f"integer pos: min={integer.min():.0f} max={integer.max():.0f}  "
          f"(embedding scale ~ {embed_scale}) -> position bulldozes meaning")
    print(f"normalized: slot 5 is {code_L10:.3f} at L=10 but {code_L100:.3f} at "
          f"L=100 -> no stable address")
    print(f"one-hot: every distinct pair is {off_diag[0]:.3f} apart -> no 'near'")
    print(f"binary flips per bit (b=0..{B-1}): {flips.tolist()}  -> halving ladder")
    print("=> survivor: a geometric-rate odometer. Sinusoids are its smooth twin.")

    # ---- FIGURE 1: the three failures + the binary survivor -------------------
    fig1, ax = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

    # range explosion: show the integer ramp for several lengths on a log y-axis
    for Lx in (16, 64, 256, 1024):
        ax[0, 0].plot(integer_position(Lx), label=f"L={Lx}")
    ax[0, 0].axhspan(-1, 1, color="green", alpha=0.2, label="embedding scale ~±1")
    ax[0, 0].set_yscale("symlog")
    ax[0, 0].set_title("Attempt 1: raw integer — magnitude explodes")
    ax[0, 0].set_xlabel("position"); ax[0, 0].set_ylabel("code value (symlog)")
    ax[0, 0].legend(fontsize=7)

    # normalization ambiguity: same absolute slot, different code per length
    for Lx in (10, 30, 100):
        ax[0, 1].plot(normalized_position(Lx), label=f"L={Lx}")
    ax[0, 1].axvline(5, color="red", ls="--", lw=1)
    ax[0, 1].scatter([5, 5, 5],
                     [normalized_position(10)[5], normalized_position(30)[5],
                      normalized_position(100)[5]], color="red", zorder=5)
    ax[0, 1].set_title("Attempt 2: normalized — slot 5 means 3 different things")
    ax[0, 1].set_xlabel("position"); ax[0, 1].set_ylabel("code value")
    ax[0, 1].legend(fontsize=7)

    # one-hot has no locality: pairwise distance matrix is flat off the diagonal
    im = ax[1, 0].imshow(pairwise_distances(one_hot_position(16)), cmap="magma")
    ax[1, 0].set_title("Attempt 3: one-hot — all distinct pairs equidistant")
    ax[1, 0].set_xlabel("position"); ax[1, 0].set_ylabel("position")
    fig1.colorbar(im, ax=ax[1, 0], fraction=0.046, label="‖e_i − e_j‖")

    # the survivor: binary counter, LSB at left, with the flip ladder visible
    ax[1, 1].imshow(counter, cmap="Greys", aspect="auto", interpolation="nearest")
    ax[1, 1].set_title("Attempt 4 ✓: binary counter — geometric flip ladder")
    ax[1, 1].set_xlabel("bit  (b=0 flips every step → b=5 every 32)")
    ax[1, 1].set_ylabel("position")
    fig1.suptitle("Phase 1: every naive code breaks — except the odometer")
    fig1.savefig("phase1_naive_attempts.png", dpi=120)

    # ---- FIGURE 2: the keystone — binary vs sinusoid, frequency-matched -------
    fig2, (axb, axs) = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    axb.imshow(counter, cmap="Greys", aspect="auto", interpolation="nearest")
    axb.set_title("binary odometer (hard 0/1 edges)")
    axb.set_xlabel("bit"); axb.set_ylabel("position")
    axs.imshow(smooth, cmap="RdBu", aspect="auto", interpolation="nearest")
    axs.set_title("cos(π·pos/2ᵇ) — same ladder, smooth")
    axs.set_xlabel("dimension"); axs.set_ylabel("position")
    fig2.suptitle("Keystone: sinusoids are the continuous version of the counter")
    fig2.savefig("phase1_keystone_binary_vs_sinusoid.png", dpi=120)

    print("saved phase1_naive_attempts.png and phase1_keystone_binary_vs_sinusoid.png")
    plt.show()


if __name__ == "__main__":
    main()
