"""
Phase 4 — The wavelength ladder: a bank of clock hands.

THE WHY:
The heatmap showed the ladder as stripes; now we plot individual dimensions as
honest curves vs position and read their wavelengths off the page. Think of a
CLOCK. The seconds hand sweeps fast — great for telling apart two nearby instants
but useless for the date. The hour hand barely moves — useless for seconds, but
it pins down where you are globally. No single hand names the time; the *tuple*
of all hands does, uniquely. Sinusoidal PE is exactly a bank of such hands: dim 0
is the seconds hand (wavelength 2π), and the wavelengths climb geometrically up to
the hour hand (wavelength 10000·2π). Fast hands give fine local resolution, slow
hands give global position, and together they stamp every position with a unique
reading.

Run me:
    python src/posenc/_04_wavelength_ladder.py
"""

import numpy as np
import matplotlib.pyplot as plt

try:
    from ._02_sinusoidal import positional_encoding, div_terms
except ImportError:
    from _02_sinusoidal import positional_encoding, div_terms


def wavelength(i, d_model, n=10000.0):
    """Analytic wavelength of pair i:  lambda_i = 2*pi * n^(2i/d).

    Frequency is omega_i = 1/n^(2i/d); a sinusoid sin(omega*p) repeats every
    2*pi/omega in p. So the wavelength is the reciprocal-frequency scaled by 2*pi.
    As i runs 0 -> d/2-1 this sweeps GEOMETRICALLY from 2*pi (i=0) up to
    2*pi*n (the slowest hand). This single line is the whole 'clock hands' story.
    """
    return 2.0 * np.pi * n ** (2.0 * i / d_model)


def measure_wavelength(column):
    """Recover the wavelength straight from the samples, no formula used.

    We find where the wave crosses zero (linearly interpolating between samples
    for sub-step accuracy), average the gap between consecutive crossings — that
    gap is a HALF wavelength — and double it. If this measured-from-the-curve
    number matches the analytic 2*pi*n^(2i/d), the picture and the formula are the
    same object. That equality is the falsifiable heart of this phase.
    """
    c = column
    sign_change = np.where(c[:-1] * c[1:] < 0)[0]      # index just before a cross
    if len(sign_change) < 2:
        return np.inf                                   # too slow to see a period
    # linear interpolation: fraction of a step where the line hits zero
    frac = c[sign_change] / (c[sign_change] - c[sign_change + 1])
    crossings = sign_change + frac
    return 2.0 * np.mean(np.diff(crossings))            # half-period * 2


def main():
    # ---- Verify the SPECIFIC article claim: pair i=6 at d=50 -------------------
    d_claim, i_claim, L_claim = 50, 6, 600
    analytic = wavelength(i_claim, d_claim)             # ~ 57.3 positions
    PE_claim = positional_encoding(L_claim, d_claim)
    measured = measure_wavelength(PE_claim[:, 2 * i_claim])   # the sin column of i

    # FALSIFIABLE CHECK #1: measured wavelength of dim i=6 (d=50) ~ analytic.
    assert abs(measured - analytic) / analytic < 0.02, "i=6,d=50 wavelength is off"

    # ---- Verify the ladder is GEOMETRIC (constant multiplicative step) ---------
    d = 64
    idx = np.arange(d // 2)
    lambdas = wavelength(idx, d)
    ratios = lambdas[1:] / lambdas[:-1]
    # FALSIFIABLE CHECK #2: every adjacent wavelength ratio is the same constant.
    assert np.allclose(ratios, ratios[0]), "wavelengths are not geometric"
    # FALSIFIABLE CHECK #3: span runs from 2*pi to 2*pi*10000 (seconds -> hour).
    assert np.isclose(lambdas[0], 2 * np.pi)
    assert np.isclose(lambdas[-1], 2 * np.pi * 10000 ** ((d - 2) / d))

    # ---- Clock hands name a UNIQUE instant: all rows distinct -----------------
    PE = positional_encoding(256, d)
    # nearest-neighbor distance between any two position rows must be > 0.
    sq = np.sum((PE[:, None, :] - PE[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(sq, np.inf)
    min_gap = np.sqrt(sq.min())
    # FALSIFIABLE CHECK #4: no two positions collide (the tuple of hands is unique).
    assert min_gap > 1e-6, "two positions share an encoding (hands not unique)"

    print(f"article claim  i=6, d=50:  analytic lambda = {analytic:.2f}, "
          f"measured = {measured:.2f}  (match)")
    print(f"ladder ratio between adjacent wavelengths: {ratios[0]:.4f} (constant)")
    print(f"wavelength span: {lambdas[0]:.2f} (seconds hand) -> "
          f"{lambdas[-1]:.0f} (hour hand)")
    print(f"min distance between any two of 256 positions: {min_gap:.3f} "
          f"(>0 -> every position uniquely named)")

    # ---- VISUALIZATION --------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

    # (1) a few hands plotted as curves vs position
    L = 256
    PEc = positional_encoding(L, d)
    p = np.arange(L)
    for i in (0, 2, 4, 8, 16):                          # seconds ... toward hour
        lam = wavelength(i, d)
        ax[0].plot(p, PEc[:, 2 * i], label=f"dim {2*i}: λ≈{lam:.1f}")
    ax[0].set_title("a few dimensions as clock hands\n"
                    "fast (fine) → slow (global)")
    ax[0].set_xlabel("position"); ax[0].set_ylabel("sin(pos / 10000^(2i/d))")
    ax[0].legend(fontsize=8, loc="upper right")

    # (2) the wavelength ladder itself: straight line on a log axis == geometric
    ax[1].semilogy(idx, lambdas, "o-")
    ax[1].axhline(2 * np.pi, color="green", ls="--", lw=1, label="2π (seconds)")
    ax[1].axhline(2 * np.pi * 10000, color="red", ls="--", lw=1,
                  label="2π·10000 (hour)")
    # mark the verified article point (recompute on the d=50 ladder scale note)
    ax[1].annotate(f"i=6,d=50\nλ≈{analytic:.0f}",
                   xy=(6, wavelength(6, d)), fontsize=8,
                   xytext=(10, wavelength(6, d) * 3),
                   arrowprops=dict(arrowstyle="->", lw=0.8))
    ax[1].set_title("wavelength ladder λ_i = 2π·10000^(2i/d)\n"
                    "straight log line = geometric progression")
    ax[1].set_xlabel("pair index i"); ax[1].set_ylabel("wavelength (log)")
    ax[1].legend(fontsize=8)

    fig.suptitle("Phase 4: a bank of clock hands, wavelengths 2π → 10000·2π")
    fig.savefig("phase4_wavelength_ladder.png", dpi=120)
    print("saved phase4_wavelength_ladder.png")
    plt.show()


if __name__ == "__main__":
    main()
