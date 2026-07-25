"""
Phase 8 — RoPE: stop ADDING the encoding; ROTATE the query and key instead.

THE WHY:
Phase 5 handed us the crown jewel: a shift in position is a ROTATION, PE(p+k) =
M(k)·PE(p), with M built from the offset alone. Phase 6 then took that beautiful
rotation and... added it onto the token embedding. Look at what that costs. The
attention score between a token at m and a token at n becomes

    (e_a + PE(m)) · (e_b + PE(n))
      = e_a·e_b  +  e_a·PE(n)  +  PE(m)·e_b  +  PE(m)·PE(n)
        content     ABSOLUTE n    ABSOLUTE m    gap only (Phase 5!)

Only the LAST term enjoys the gap-only property we worked so hard for. The two
cross terms leak absolute position straight into the score, and the model has to
learn to cope with them. The relative-position gift is real but diluted.

RoPE (Su et al., 2021 — the encoding in Llama, Mistral, Qwen, Gemma) fixes this
by refusing to add anything. Take the SAME rotation M from Phase 5 and apply it
directly to the query and key vectors: q_m := M(m)·q, k_n := M(n)·k. Now, because
M is orthogonal and rotations compose (M(a)·M(b) = M(a+b), M(m)^T = M(-m)):

    (M(m)·q) · (M(n)·k) = qᵀ M(m)ᵀ M(n) k = qᵀ M(n−m) k

The absolute positions m and n CANCEL. Not approximately, not "the model can
learn to ignore them" — they algebraically vanish, leaving a function of the gap
n−m alone. Every cross term is gone. That is the whole idea.

Two structural consequences fall out for free:
  • A rotation preserves length, so ‖M(p)·q‖ = ‖q‖. RoPE cannot bulldoze the
    content vector the way a badly-scaled additive code could (recall Phase 1).
  • Position lives in an ANGLE now. Want a longer context than you trained on?
    Shrink the angles (feed p/s instead of p) and the learned relative geometry
    stretches with it. That single knob is what NTK-scaling and YaRN turn.

Applied inside every attention layer, to Q and K only — never to V, which
carries content, not position.

Run me:
    python src/posenc/_08_rope.py
"""

import numpy as np
import matplotlib.pyplot as plt

try:
    from ._00_attention_is_orderless import attention, softmax
    from ._02_sinusoidal import div_terms, positional_encoding
    from ._05_relative_position import analytic_M
except ImportError:
    from _00_attention_is_orderless import attention, softmax
    from _02_sinusoidal import div_terms, positional_encoding
    from _05_relative_position import analytic_M


# ---------------------------------------------------------------------------
# The rotation — already built in Phase 5, we just aim it somewhere new
# ---------------------------------------------------------------------------
def rope_matrix(d_model, pos, n=10000.0):
    """R(pos): the block-diagonal rotation RoPE applies at position `pos`.

    This is LITERALLY Phase 5's analytic_M with the offset k reinterpreted as an
    absolute position. Worth pausing on. In Phase 5, M(k) was "the map that
    advances any position by k". Here R(p) is "the map that carries position 0 to
    position p" — the same matrix, because M(p)·PE(0) = PE(p) (PE(0) is the pair
    [sin 0, cos 0] = [0, 1], the hands at 12 o'clock).

    So RoPE invents no new machinery. We derived its rotation in Phase 5 and then
    spent Phase 6 throwing it away by adding. This phase spends it properly.
    """
    return analytic_M(d_model, pos, n)


def apply_rope(X, positions=None, n=10000.0):
    """Rotate every row of X by its own position — the vectorized form.

    Row p of X is a query (or key) vector for the token in slot p. We spin each of
    its d/2 clock-hand pairs (x[2i], x[2i+1]) by angle p·omega_i.

    WHY WE DON'T BUILD THE MATRIX: rope_matrix(d, p) is a d×d array that is ~zero
    everywhere except d/2 little 2×2 blocks. Materializing it per position, then
    doing a d×d matmul, is O(d²) of which O(d²−2d) is multiplying by zero. The
    pair-wise form below is O(d) and is what every real implementation ships. We
    prove the two agree to 1e-12 in main() — the same trust anchor Phase 2 used
    against its literal double loop.

    Convention matches Phase 5's rotation_block, [[c, s], [-s, c]]:
        x'[2i]   =  cos(theta)·x[2i] + sin(theta)·x[2i+1]
        x'[2i+1] = -sin(theta)·x[2i] + cos(theta)·x[2i+1]
    """
    L, d = X.shape
    if positions is None:
        positions = np.arange(L, dtype=float)
    positions = np.asarray(positions, dtype=float)

    omegas = div_terms(d, n)                        # (d/2,) — the Phase-2 ladder
    theta = positions[:, None] * omegas[None, :]    # (L, d/2) — angle per hand
    c, s = np.cos(theta), np.sin(theta)

    x_even, x_odd = X[:, 0::2], X[:, 1::2]          # the two coords of each hand
    out = np.empty_like(X)
    out[:, 0::2] = c * x_even + s * x_odd
    out[:, 1::2] = -s * x_even + c * x_odd
    return out


def projections(rng, d):
    """Wq, Wk, Wv drawn at the scale a real transformer actually uses: 1/sqrt(d).

    THIS SCALING IS NOT COSMETIC, and finding out why cost a red test. Draw the
    projections from a plain N(0,1) instead and the entries of Q and K get std
    ~sqrt(d); their dot product over d dims then has std ~d, so even after the
    1/sqrt(d) in attention the scores arrive with std ~sqrt(d)·... — big enough
    that softmax SATURATES. The mean peak attention weight hits 0.998: the head
    has collapsed into a hard argmax.

    A saturated head is numb. It still receives RoPE's rotation, but the softmax
    has no gradient left to express it, so permuting the tokens moves the output
    by ~1e-9 — indistinguishable from "positional encoding did nothing". The claim
    of this phase would look FALSE for a reason that has nothing to do with RoPE.

    Scaling by 1/sqrt(d) keeps the scores O(1), the softmax soft (peak ~0.65), and
    the order effect a healthy ~1e-1. Real inits do this for the same reason.
    """
    return tuple(rng.standard_normal((d, d)) / np.sqrt(d) for _ in range(3))


def rope_attention(X, Wq, Wk, Wv, positions=None):
    """Phase 0's attention, with RoPE spliced in at the only place it belongs.

    Compare to Phase 6: there we modified the INPUT (X = emb + PE) and left
    attention untouched. Here X is left alone — pure content, no position — and we
    rotate Q and K after projection, inside the head.

    V IS DELIBERATELY NOT ROTATED. Q·K is a *similarity*, and that's where we want
    position to speak. V is the payload being averaged; spinning it would corrupt
    the content the head is trying to retrieve. Position belongs in the scores,
    not in the values.
    """
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    Q = apply_rope(Q, positions)                    # <- the entire diff
    K = apply_rope(K, positions)                    # <-
    scores = (Q @ K.T) / np.sqrt(Q.shape[-1])
    return softmax(scores, axis=-1) @ V


# ---------------------------------------------------------------------------
# Score matrices — the cleanest way to SEE absolute position leak (or not)
# ---------------------------------------------------------------------------
def rope_score_matrix(q, k, L):
    """S[m, n] = (R(m)·q) · (R(n)·k) for one fixed q and k at every slot pair.

    The experimental trick: hold the CONTENT constant (the same q at every m, the
    same k at every n) so that every bit of variation in S is caused by position
    and nothing else. If RoPE's claim holds, S[m,n] can depend only on n−m — which
    means S is constant along each diagonal. A matrix constant along its diagonals
    is called Toeplitz, and Toeplitz-ness is the claim made visible.
    """
    Qm = apply_rope(np.tile(q, (L, 1)))             # same q, rotated by its slot
    Kn = apply_rope(np.tile(k, (L, 1)))             # same k, rotated by its slot
    return Qm @ Kn.T


def additive_score_matrix(q, k, L):
    """The Phase-6 comparison: S[m, n] = (q + PE(m)) · (k + PE(n)).

    Expand it and you get content + q·PE(n) + PE(m)·k + PE(m)·PE(n). The last term
    is gap-only (Phase 5 proved it), but the two cross terms carry raw absolute m
    and n. So this matrix is NOT Toeplitz, and the per-diagonal spread we measure
    in main() is exactly the size of that leak.
    """
    PE = positional_encoding(L, len(q))
    return (q[None, :] + PE) @ (k[None, :] + PE).T


def diagonal_spread(S):
    """Std of the entries along each diagonal offset — 0 iff S is Toeplitz.

    This is the single number that separates the two schemes. RoPE should land at
    machine epsilon; the additive score should not.
    """
    L = S.shape[0]
    return np.array([S.diagonal(off).std() for off in range(-(L - 1), L)])


def main():
    rng = np.random.default_rng(8)
    d, L = 16, 48

    q = rng.standard_normal(d)                      # one fixed query vector
    k = rng.standard_normal(d)                      # one fixed key vector

    # ---- TRUST ANCHOR: the fast pairwise form == the literal matrix multiply --
    X = rng.standard_normal((L, d))
    fast = apply_rope(X)
    literal = np.vstack([rope_matrix(d, p) @ X[p] for p in range(L)])
    max_err = np.abs(fast - literal).max()
    # FALSIFIABLE CHECK #1: O(d) pair rotation == O(d²) R(p)·x, element for element.
    assert max_err < 1e-12, f"vectorized RoPE disagrees with R(p)·x ({max_err})"

    # ---- R is a genuine rotation, and rotations COMPOSE -----------------------
    R3, R5 = rope_matrix(d, 3), rope_matrix(d, 5)
    # FALSIFIABLE CHECK #2: R(0)=I, RᵀR=I, det=+1, and R(3)·R(5) = R(8).
    # The composition law is what makes the absolute positions cancel below; if it
    # failed, RoPE's whole algebra would collapse.
    assert np.allclose(rope_matrix(d, 0), np.eye(d)), "R(0) is not the identity"
    assert np.allclose(R5 @ R5.T, np.eye(d), atol=1e-12), "R is not orthogonal"
    assert np.isclose(np.linalg.det(R5), 1.0), "R is not a proper rotation"
    assert np.allclose(R3 @ R5, rope_matrix(d, 8), atol=1e-12), "R(a)R(b) != R(a+b)"

    # ---- A rotation cannot change a vector's length ---------------------------
    rope_norms = np.linalg.norm(apply_rope(np.tile(q, (L, 1))), axis=1)
    add_norms = np.linalg.norm(q[None, :] + positional_encoding(L, d), axis=1)
    # FALSIFIABLE CHECK #3: RoPE preserves ‖q‖ exactly at every position; ADDING
    # does not — the additive code inflates and deflates the vector as p moves.
    assert np.allclose(rope_norms, np.linalg.norm(q)), "RoPE changed the norm!"
    assert add_norms.std() > 1e-3, "expected the additive code to perturb the norm"

    # ---- THE CORE CLAIM: absolute position cancels ---------------------------
    # (R(m)q)·(R(n)k) == qᵀ R(n−m) k, for every pair, regardless of where they sit.
    pairs = [(3, 7), (30, 34), (100, 104), (10_000, 10_004)]   # all have gap 4
    scores_gap4 = [apply_rope(q[None, :], [m])[0] @ apply_rope(k[None, :], [n])[0]
                   for m, n in pairs]
    # FALSIFIABLE CHECK #4: same gap ⇒ same score, whether the pair sits at slot 3
    # or slot 10,000. This is the property Phase 6's addition could not deliver.
    assert np.ptp(scores_gap4) < 1e-9, f"score leaked absolute position {scores_gap4}"
    closed_form = q @ rope_matrix(d, 4) @ k                    # qᵀ R(gap) k
    assert np.isclose(scores_gap4[0], closed_form), "score != qᵀR(n−m)k"

    # ---- Toeplitz or not: RoPE vs the additive scheme, side by side -----------
    S_rope = rope_score_matrix(q, k, L)
    S_add = additive_score_matrix(q, k, L)
    spread_rope = diagonal_spread(S_rope).max()
    spread_add = diagonal_spread(S_add).max()
    # FALSIFIABLE CHECK #5: RoPE's score matrix is Toeplitz to machine precision.
    # The additive one is not — and the gap between these two numbers IS the leak.
    assert spread_rope < 1e-9, f"RoPE score is not Toeplitz ({spread_rope})"
    assert spread_add > 1e-2, f"additive score looks Toeplitz?! ({spread_add})"

    # ---- Phase 0's wound, healed WITHOUT adding anything to the input ---------
    vocab = 6
    E = rng.standard_normal((vocab, d))
    Wq, Wk, Wv = projections(rng, d)                # 1/sqrt(d) — see the docstring
    ids = np.array([1, 2, 3])                       # "dog bites man"
    perm = np.array([2, 1, 0])                      # "man bites dog"
    out = rope_attention(E[ids], Wq, Wk, Wv)
    out_p = rope_attention(E[ids[perm]], Wq, Wk, Wv)
    # FALSIFIABLE CHECK #6: permuting the tokens is no longer a clean reshuffle —
    # order matters now. Note what we did NOT do: nothing was added to E[ids]. The
    # input is pure content; position entered only as a rotation inside the head.
    assert not np.allclose(out_p, out[perm]), "RoPE failed to inject order"
    # and the bare (un-roped) attention on the same input is STILL order-blind:
    assert np.allclose(attention(E[ids[perm]], Wq, Wk, Wv),
                       attention(E[ids], Wq, Wk, Wv)[perm])

    # ---- Position is an ANGLE, so context length is a knob (NTK / YaRN) -------
    # Feed p/s instead of p: every angle shrinks by s, so a sequence s× longer
    # occupies the same angular range the model trained on. The relative geometry
    # stretches instead of running off the end.
    s = 4.0
    long_pos = np.arange(0, 4 * L, dtype=float)     # a sequence 4x the training len
    squeezed = apply_rope(np.tile(q, (len(long_pos), 1)), long_pos / s)
    assert np.all(np.isfinite(squeezed))
    assert np.allclose(np.linalg.norm(squeezed, axis=1), np.linalg.norm(q))

    print(f"vectorized RoPE vs literal R(p)·x: max abs error = {max_err:.2e}  (match)")
    print(f"R(0)=I: {np.allclose(rope_matrix(d,0), np.eye(d))}, "
          f"orthogonal: {np.allclose(R5 @ R5.T, np.eye(d))}, "
          f"det = {np.linalg.det(R5):.4f}, R(3)R(5)=R(8): "
          f"{np.allclose(R3 @ R5, rope_matrix(d, 8))}")
    print(f"‖q‖ under RoPE: constant {rope_norms[0]:.4f} (std {rope_norms.std():.1e})  "
          f"vs under ADD: {add_norms.min():.2f}..{add_norms.max():.2f} "
          f"(std {add_norms.std():.3f})")
    print(f"score at gap 4, pairs {pairs}:")
    print(f"   {[f'{v:.6f}' for v in scores_gap4]}  -> identical (absolute pos cancels)")
    print(f"   closed form qᵀR(4)k = {closed_form:.6f}")
    print(f"diagonal spread — RoPE: {spread_rope:.2e} (Toeplitz = gap-only)  "
          f"ADD: {spread_add:.2e} (leaks absolute position)")
    print(f"RoPE breaks order-blindness without touching the input: "
          f"{not np.allclose(out_p, out[perm])}")

    # ---- VISUALIZATION --------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3), constrained_layout=True)

    # (1) RoPE scores: perfectly constant along every diagonal (Toeplitz)
    im0 = ax[0].imshow(S_rope, cmap="RdBu", aspect="auto")
    ax[0].set_title("RoPE: (R(m)q)·(R(n)k)\nconstant along diagonals → gap-only")
    ax[0].set_xlabel("key position n"); ax[0].set_ylabel("query position m")
    fig.colorbar(im0, ax=ax[0], fraction=0.046)

    # (2) additive scores: diagonal structure smeared by absolute-position terms
    im1 = ax[1].imshow(S_add, cmap="RdBu", aspect="auto")
    ax[1].set_title("ADD: (q+PE(m))·(k+PE(n))\ncross terms leak absolute m, n")
    ax[1].set_xlabel("key position n"); ax[1].set_ylabel("query position m")
    fig.colorbar(im1, ax=ax[1], fraction=0.046)

    # (3) the leak, quantified: spread along each diagonal
    offs = np.arange(-(L - 1), L)
    ax[2].semilogy(offs, np.maximum(diagonal_spread(S_rope), 1e-18), label="RoPE")
    ax[2].semilogy(offs, np.maximum(diagonal_spread(S_add), 1e-18), label="additive PE")
    ax[2].set_title("spread of scores along each diagonal\n0 ⇒ depends only on the gap")
    ax[2].set_xlabel("diagonal offset n − m"); ax[2].set_ylabel("std (log)")
    ax[2].legend(fontsize=8)

    fig.suptitle("Phase 8: RoPE — rotate Q and K, and absolute position cancels")
    fig.savefig("phase8_rope.png", dpi=120)
    print("saved phase8_rope.png")
    plt.show()


if __name__ == "__main__":
    main()
