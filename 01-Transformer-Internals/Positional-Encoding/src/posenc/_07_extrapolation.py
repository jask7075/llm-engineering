"""
Phase 7 — Extrapolation: why a FUNCTION beats a lookup TABLE.

THE WHY:
Look back at the §3.5 formula — there is no L in it. PE(pos) is a closed-form
function evaluated at one position at a time; position 100000 is computed exactly
like position 3, no table, no cutoff. Contrast a LEARNED positional embedding: a
trained table with one row per slot up to some max length. Ask it for position
9999 when it only has 512 rows and it has literally nothing to say — the row
doesn't exist. That is the paper's stated reason for choosing sinusoids: "it may
allow the model to extrapolate to sequence lengths longer than the ones
encountered during training." And it's not just that the values exist out there —
the Phase-5 rotation still holds at any position (PE(P+k)=M(k)PE(P) at P=100000
just as at P=0), so the *relative* geometry the model learned near training
lengths remains valid arbitrarily far away. A ruler you can keep unrolling, versus
a ruler that simply ends.

Run me:
    python src/posenc/_07_extrapolation.py
"""

import numpy as np
import matplotlib.pyplot as plt

try:
    from ._02_sinusoidal import div_terms, positional_encoding
    from ._05_relative_position import analytic_M
except ImportError:
    from _02_sinusoidal import div_terms, positional_encoding
    from _05_relative_position import analytic_M


def pe_at(positions, d_model, n=10000.0):
    """Encoding at ARBITRARY positions — the point of a closed form.

    `positional_encoding(L, d)` builds rows 0..L-1; to get position 100000 we'd
    waste a 100001-row array. Because PE is a function, we just evaluate it at
    whatever positions we like — a far-future index costs the same as a small one.
    This is exactly what a learned lookup table cannot do.
    """
    positions = np.asarray(positions, dtype=float)
    freqs = div_terms(d_model, n)
    angles = positions[:, None] * freqs[None, :]
    PE = np.empty((len(positions), d_model))
    PE[:, 0::2] = np.sin(angles)
    PE[:, 1::2] = np.cos(angles)
    return PE


def learned_table(max_len, d_model, seed=0):
    """A stand-in for nn.Embedding(max_len, d): a finite trained table."""
    return np.random.default_rng(seed).standard_normal((max_len, d_model))


def learned_pe(pos, table):
    """Look up a learned positional vector — or admit defeat past the table.

    The whole asymmetry of the phase: outside [0, max_len) there is NO answer. A
    learned table cannot invent a row it never trained. We return None to make the
    'undefined' concrete rather than crash.
    """
    if 0 <= pos < len(table):
        return table[pos]
    return None


def main():
    d = 64
    L_train = 128                                   # pretend we trained up to here

    # ---- well-defined arbitrarily far out ------------------------------------
    far = np.array([0, 1000, 50_000, 1_000_000], dtype=float)
    PE_far = pe_at(far, d)
    # FALSIFIABLE CHECK #1: finite and bounded in [-1,1] even at a million.
    assert np.all(np.isfinite(PE_far)), "encoding blew up at large position"
    assert np.all(np.abs(PE_far) <= 1.0 + 1e-9), "encoding left [-1,1]"

    # ---- pe_at agrees with the row-builder on the overlap (sanity) -----------
    assert np.allclose(pe_at(np.arange(50), d), positional_encoding(50, d))

    # ---- smoothness far from training: tiny step-to-step change --------------
    near = pe_at(np.arange(1_000_000, 1_000_200), d)
    max_step = np.abs(np.diff(near, axis=0)).max()
    # FALSIFIABLE CHECK #2: consecutive positions stay close (Lipschitz, no jumps)
    assert max_step < 1.0, f"encoding is not smooth far out (jump {max_step})"

    # ---- the Phase-5 rotation STILL holds at extreme positions ---------------
    k = 7
    M = analytic_M(d, k)
    test_P = [0.0, 100.0, 10_000.0, 1_000_000.0]
    rot_errs = [np.linalg.norm(M @ pe_at([P], d)[0] - pe_at([P + k], d)[0])
                for P in test_P]
    # FALSIFIABLE CHECK #3: PE(P+k)=M(k)PE(P) far beyond any training length.
    assert max(rot_errs) < 1e-6, f"relative rotation broke far out ({rot_errs})"

    # ---- the learned table simply has no answer past its length --------------
    table = learned_table(L_train, d)
    assert learned_pe(50, table) is not None          # inside the table: fine
    assert learned_pe(5000, table) is None            # outside: undefined
    sin_at_5000 = pe_at([5000], d)[0]                 # sinusoid: just works
    assert np.all(np.isfinite(sin_at_5000))

    print(f"PE at positions {far.astype(int).tolist()}: finite & bounded = "
          f"{np.all(np.abs(PE_far) <= 1 + 1e-9)}")
    print(f"max step between adjacent positions near 1,000,000: {max_step:.4f} "
          f"(smooth, no jumps)")
    print(f"‖M(k)·PE(P) − PE(P+k)‖ at P={test_P}: "
          f"{[f'{e:.1e}' for e in rot_errs]}  (rotation holds anywhere)")
    print(f"learned table (max_len={L_train}) at pos 5000: "
          f"{learned_pe(5000, table)}  vs  sinusoid: defined")

    # ---- VISUALIZATION --------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3), constrained_layout=True)

    # (1) smooth, bounded continuation across a huge range (a mid-frequency dim)
    P = np.linspace(0, 50_000, 5000)
    ax[0].plot(P, pe_at(P, d)[:, 46])
    ax[0].set_title("a dimension over 0..50,000\nstill smooth, still in [−1,1]")
    ax[0].set_xlabel("position"); ax[0].set_ylabel("PE[:, 46]")
    ax[0].set_ylim(-1.2, 1.2)

    # (2) function vs table past the training cutoff
    P2 = np.arange(0, 400)
    ax[1].plot(P2, pe_at(P2, d)[:, 20], label="sinusoid (a function)")
    inside = np.arange(L_train)
    ax[1].scatter(inside, learned_table(L_train, d)[:, 20] * 0.3,
                  s=6, color="gray", label="learned table (rows exist)")
    ax[1].axvspan(L_train, 400, color="red", alpha=0.12)
    ax[1].axvline(L_train, color="red", ls="--", lw=1)
    ax[1].text(L_train + 8, 0.8, "beyond training:\nlearned = ∅,\nsinusoid = defined",
               fontsize=8, color="darkred")
    ax[1].set_title("function extrapolates; table just ends")
    ax[1].set_xlabel("position"); ax[1].set_ylabel("dim 20 value")
    ax[1].legend(fontsize=7, loc="lower left")

    # (3) relative rotation error stays ~0 no matter how far out
    ax[2].semilogy(range(len(test_P)), np.maximum(rot_errs, 1e-18), "o-")
    ax[2].set_xticks(range(len(test_P)))
    ax[2].set_xticklabels([f"{int(p)}" for p in test_P], rotation=30)
    ax[2].set_title("‖M(k)·PE(P) − PE(P+k)‖\nrelative geometry survives extrapolation")
    ax[2].set_xlabel("base position P"); ax[2].set_ylabel("error (log)")

    fig.suptitle("Phase 7: a closed-form ruler you can keep unrolling")
    fig.savefig("phase7_extrapolation.png", dpi=120)
    print("saved phase7_extrapolation.png")
    plt.show()


if __name__ == "__main__":
    main()
