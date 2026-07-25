"""
Phase 5 — The unforgettable core: a shift in position is a ROTATION.

THE WHY:
Here is the property the whole paper was built around. Take any clock hand —
the (sin, cos) pair at one frequency. Moving from position p to p+k spins that
hand by a FIXED angle omega*k that depends only on the offset k, never on where
you started. That is the definition of a rotation, and a rotation is a LINEAR
map. So PE(p+k) = M(k) · PE(p) with the SAME matrix M(k) for every p. The payoff:
the dot product PE(a)·PE(b) collapses to a sum of cos(omega_i·(a−b)) — a function
of the GAP a−b alone, not of absolute position. That is exactly the signal
attention needs: "how far apart are these two tokens", available as a plain dot
product, identical whether the pair sits at the start or the end of the sequence.
Analogy: turn a clock forward 15 minutes and every hand advances by the same
angle regardless of the current time — so "15 minutes later" looks the same at
3:00 or at 9:00. Relative time is built into the geometry.

Run me:
    python src/posenc/_05_relative_position.py
"""

import numpy as np
import matplotlib.pyplot as plt

try:
    from ._02_sinusoidal import positional_encoding, div_terms
except ImportError:
    from _02_sinusoidal import positional_encoding, div_terms


def rotation_block(omega, k):
    """The analytic 2x2 that advances ONE clock hand by offset k.

    With our convention pair = [sin(omega*p), cos(omega*p)], angle addition gives
        sin(omega(p+k)) =  cos(omega k)·sin(omega p) + sin(omega k)·cos(omega p)
        cos(omega(p+k)) = -sin(omega k)·sin(omega p) + cos(omega k)·cos(omega p)
    i.e. multiply by
        [[ cos(omega k),  sin(omega k)],
         [-sin(omega k),  cos(omega k)]]
    Note what's NOT here: p. The matrix is built from k and the frequency only.
    That absence is the entire point of the phase.
    """
    c, s = np.cos(omega * k), np.sin(omega * k)
    return np.array([[c, s], [-s, c]])


def analytic_M(d_model, k, n=10000.0):
    """Full block-diagonal rotation: one rotation_block per frequency."""
    omegas = div_terms(d_model, n)
    M = np.zeros((d_model, d_model))
    for i, w in enumerate(omegas):
        M[2 * i:2 * i + 2, 2 * i:2 * i + 2] = rotation_block(w, k)
    return M


def solve_M(PE, k, n_fit):
    """Recover M(k) from DATA by least squares, using no rotation formula at all.

    We feed the solver only a handful of (PE(p), PE(p+k)) examples (positions
    0..n_fit) and ask: what map turns the first into the second? Then we test it
    on positions it never saw.

    WHY BLOCK BY BLOCK, NOT ONE GIANT d×d SOLVE: tempting to fit the full matrix
    via M = B·pinv(A) over all d dimensions at once. It FAILS to generalize here,
    and the failure is a lesson. Over a short position window the slow dimensions
    barely move — their cosines all sit at ~1 — so the data matrix is rank-
    deficient, M is underdetermined, and the min-norm solution overfits the fit
    window (held-out error ~1e-4, not ~1e-13). We already PROVED in Phase 2 that
    dims (2i, 2i+1) form one frequency pair, so we solve each well-conditioned 2×2
    rotation on its own. Each B_i = M_i · A_i with A_i the two rows of that pair.
    """
    d = PE.shape[1]
    M = np.zeros((d, d))
    for i in range(d // 2):
        A = PE[:n_fit, 2 * i:2 * i + 2].T          # (2, n_fit): this pair's rows
        B = PE[k:k + n_fit, 2 * i:2 * i + 2].T      # (2, n_fit): same pair, +k
        M[2 * i:2 * i + 2, 2 * i:2 * i + 2] = B @ np.linalg.pinv(A)
    return M


def dot_vs_offset(PE, base_positions, max_offset):
    """PE(a)·PE(a+delta) for several base positions a, as a function of delta.

    If the curves for different a land on top of each other, the dot product
    depends only on the offset delta — the claim, made visual.
    """
    offsets = np.arange(max_offset)
    curves = {}
    for a in base_positions:
        curves[a] = np.array([PE[a] @ PE[a + d] for d in offsets])
    return offsets, curves


def main():
    d, L, k = 16, 80, 5
    PE = positional_encoding(L, d)

    # ---- Recover M(k) from a few examples, then test on UNSEEN positions ------
    n_fit = 2 * d                                   # 32 fit positions
    M = solve_M(PE, k, n_fit)
    # verify on EVERY valid position 0..L-k-1 (most are held out of the fit)
    errs = [np.linalg.norm(M @ PE[p] - PE[p + k]) for p in range(L - k)]
    max_err = max(errs)
    held_out_err = max(errs[n_fit:])                # positions never fitted

    # FALSIFIABLE CHECK #1: one matrix (from k alone) maps EVERY position+k.
    # If PE(p+k) depended on p in any nonlinear/position-specific way, the matrix
    # fitted on positions 0..31 could not nail positions 32..74. It does.
    assert held_out_err < 1e-9, f"M(k) failed to generalize ({held_out_err})"

    # FALSIFIABLE CHECK #2: the recovered M equals the analytic rotation, and is
    # an actual rotation (orthogonal, determinant +1).
    M_true = analytic_M(d, k)
    assert np.allclose(M, M_true, atol=1e-8), "recovered M != analytic rotation"
    assert np.allclose(M @ M.T, np.eye(d), atol=1e-8), "M is not orthogonal"
    assert np.isclose(np.linalg.det(M), 1.0), "M is not a proper rotation"

    # ---- The consequence: dot product depends only on the GAP ----------------
    bases = [0, 10, 20, 40, 60]
    offsets, curves = dot_vs_offset(PE, bases, max_offset=L - max(bases))
    stacked = np.vstack([curves[a] for a in bases])
    spread = stacked.std(axis=0).max()              # variation across base pos
    # analytic kernel: sum_i cos(omega_i · delta)
    omegas = div_terms(d)
    analytic_dot = np.array([np.sum(np.cos(omegas * dlt)) for dlt in offsets])

    # FALSIFIABLE CHECK #3: for each offset, the dot product is the SAME no matter
    # the absolute base position (collapses to one curve), and equals sum cos.
    assert spread < 1e-9, f"dot product leaks absolute position (spread {spread})"
    assert np.allclose(curves[0], analytic_dot, atol=1e-8), "dot != sum of cosines"

    print(f"M(k) fit on positions 0..{n_fit-1}; max error on ALL positions = "
          f"{max_err:.2e}, held-out max = {held_out_err:.2e}")
    print("recovered 2x2 block for the fastest hand vs analytic rotation:")
    print(f"   data:     {M[0,0]:+.4f} {M[0,1]:+.4f} / {M[1,0]:+.4f} {M[1,1]:+.4f}")
    print(f"   analytic: {M_true[0,0]:+.4f} {M_true[0,1]:+.4f} / "
          f"{M_true[1,0]:+.4f} {M_true[1,1]:+.4f}")
    print(f"M orthogonal (M Mᵀ=I): {np.allclose(M @ M.T, np.eye(d))}, "
          f"det = {np.linalg.det(M):.4f}")
    print(f"dot product spread across base positions: {spread:.2e} "
          f"(≈0 -> depends only on offset)")

    # ---- VISUALIZATION --------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

    # (1) dot vs offset for several base positions: they COLLAPSE onto one curve
    for a in bases:
        ax[0].plot(offsets, curves[a], alpha=0.7, label=f"base pos a={a}")
    ax[0].plot(offsets, analytic_dot, "k--", lw=1.2, label="Σ cos(ωᵢ·δ)")
    ax[0].set_title("PE(a)·PE(a+δ) vs offset δ\n"
                    "all base positions collapse → depends only on |gap|")
    ax[0].set_xlabel("offset δ = b − a"); ax[0].set_ylabel("dot product")
    ax[0].legend(fontsize=8)

    # (2) M(k) as a heatmap: block-diagonal 2x2 rotations, zero elsewhere
    im = ax[1].imshow(M, cmap="RdBu", vmin=-1, vmax=1)
    ax[1].set_title(f"M(k={k}): block-diagonal rotations\n"
                    "(one 2×2 spin per clock hand, off-blocks = 0)")
    ax[1].set_xlabel("dimension"); ax[1].set_ylabel("dimension")
    fig.colorbar(im, ax=ax[1], fraction=0.046)

    fig.suptitle("Phase 5: shift = rotation ⇒ dot product encodes relative distance")
    fig.savefig("phase5_relative_position.png", dpi=120)
    print("saved phase5_relative_position.png")
    plt.show()


if __name__ == "__main__":
    main()
