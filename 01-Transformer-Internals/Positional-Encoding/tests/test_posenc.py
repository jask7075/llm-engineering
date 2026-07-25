"""Test suite — kept green at every phase.

Right now it locks down Phase 0's claim (permutation equivariance) plus a couple
of sanity invariants. Later phases will add: encoding shape, sin/cos pairing,
the M(k) rotation property, and determinism.
"""

import numpy as np

from posenc._00_attention_is_orderless import (
    attention,
    softmax,
    permutation_matrix,
)
from posenc._01_naive_attempts import (
    normalized_position,
    one_hot_position,
    pairwise_distances,
    binary_counter,
    flips_per_bit,
)
from posenc._02_sinusoidal import (
    positional_encoding,
    positional_encoding_loop,
    div_terms,
)
from posenc._03_heatmap import zero_crossings, predicted_crossings
from posenc._04_wavelength_ladder import wavelength, measure_wavelength
from posenc._05_relative_position import (
    rotation_block,
    analytic_M,
    solve_M,
    dot_vs_offset,
)
from posenc._06_add_not_concat import embed, encode
from posenc._07_extrapolation import pe_at, learned_table, learned_pe
from posenc._08_rope import (
    rope_matrix,
    apply_rope,
    rope_attention,
    rope_score_matrix,
    additive_score_matrix,
    diagonal_spread,
    projections,
)


def _toy_setup(seed=0, seq_len=4, d_model=8):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((seq_len, d_model))
    Wq = rng.standard_normal((d_model, d_model))
    Wk = rng.standard_normal((d_model, d_model))
    Wv = rng.standard_normal((d_model, d_model))
    return X, Wq, Wk, Wv


def test_softmax_rows_sum_to_one():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((5, 7)) * 50.0  # big values: would overflow if naive
    p = softmax(x, axis=-1)
    assert np.allclose(p.sum(axis=-1), 1.0)
    assert np.all(p >= 0.0)


def test_attention_is_permutation_equivariant():
    """attention(P @ X) == P @ attention(X) for any permutation P."""
    X, Wq, Wk, Wv = _toy_setup()
    perm = np.array([2, 0, 3, 1])
    out = attention(X, Wq, Wk, Wv)
    out_perm = attention(X[perm], Wq, Wk, Wv)
    assert np.allclose(out_perm, out[perm])


def test_permutation_actually_moves_rows():
    """Guard against a trivially-passing equivariance test."""
    X, Wq, Wk, Wv = _toy_setup()
    perm = np.array([2, 0, 3, 1])
    out = attention(X, Wq, Wk, Wv)
    out_perm = attention(X[perm], Wq, Wk, Wv)
    assert not np.allclose(out_perm, out)


def test_permutation_matrix_reorders_rows():
    X, *_ = _toy_setup()
    perm = np.array([2, 0, 3, 1])
    P = permutation_matrix(perm)
    assert np.allclose(P @ X, X[perm])


# ----------------------------- Phase 1 -------------------------------------
def test_normalized_position_is_length_dependent():
    """Same absolute slot -> different code at different lengths (the failure)."""
    assert not np.isclose(normalized_position(10)[5], normalized_position(100)[5])


def test_one_hot_has_no_locality():
    """Every distinct pair of positions is exactly sqrt(2) apart."""
    D = pairwise_distances(one_hot_position(16))
    off_diag = D[~np.eye(16, dtype=bool)]
    assert np.allclose(off_diag, np.sqrt(2))


def test_binary_counter_matches_analytic_bits():
    """Column b must equal bit b of the position index."""
    L, B = 64, 6
    C = binary_counter(L, B)
    assert C.shape == (L, B)
    for b in range(B):
        expected = (np.arange(L) >> b) & 1
        assert np.array_equal(C[:, b], expected)


def test_binary_flip_rate_ladder_strictly_decreases():
    """The keystone: each higher bit flips strictly fewer times (geometric)."""
    flips = flips_per_bit(binary_counter(64, 6))
    assert np.all(np.diff(flips) < 0)
    # bit b flips ~ L / 2**(b+1) times; check the LSB flips the most.
    assert flips[0] == max(flips)


# ----------------------------- Phase 2 -------------------------------------
def test_pe_shape():
    assert positional_encoding(50, 32).shape == (50, 32)


def test_pe_vectorized_matches_literal_loop():
    """The trust anchor: fast form == slow double loop, element for element."""
    PE = positional_encoding(40, 16)
    PE_loop = positional_encoding_loop(40, 16)
    assert np.abs(PE - PE_loop).max() < 1e-12


def test_pe_sin_cos_pairs_are_unit_norm():
    """Even/odd dims share a frequency => sin^2 + cos^2 == 1 per pair."""
    PE = positional_encoding(60, 32)
    pair_norm = PE[:, 0::2] ** 2 + PE[:, 1::2] ** 2
    assert np.allclose(pair_norm, 1.0)


def test_pe_position_zero_is_sin0_cos0():
    PE = positional_encoding(10, 16)
    assert np.allclose(PE[0, 0::2], 0.0)   # sin(0)
    assert np.allclose(PE[0, 1::2], 1.0)   # cos(0)


def test_div_terms_are_geometric_and_distinct():
    """Frequency ladder must be strictly decreasing & geometric (const ratio)."""
    f = div_terms(32)
    assert np.all(np.diff(f) < 0)                 # strictly decreasing
    ratios = f[1:] / f[:-1]
    assert np.allclose(ratios, ratios[0])         # constant ratio == geometric


def test_pe_is_deterministic():
    assert np.array_equal(positional_encoding(20, 16), positional_encoding(20, 16))


def test_div_terms_rejects_odd_d_model():
    import pytest
    with pytest.raises(ValueError):
        div_terms(15)


# ----------------------------- Phase 3 -------------------------------------
def test_stripes_get_slower_with_dimension():
    """Zero-crossings (oscillation rate) must be non-increasing across dims."""
    L, d = 128, 64
    PE = positional_encoding(L, d)
    sin_cols = PE[:, 0::2]
    measured = np.array([zero_crossings(sin_cols[:, j]) for j in range(d // 2)])
    assert measured[0] > measured[-1]
    assert np.all(np.diff(measured) <= 0)


def test_fastest_stripe_matches_predicted_rate():
    """The picture agrees with the formula: dim 0 crosses ~ L/pi times."""
    L, d = 128, 64
    PE = positional_encoding(L, d)
    freqs = div_terms(d)
    measured0 = zero_crossings(PE[:, 0])
    assert abs(measured0 - predicted_crossings(L, freqs[0])) <= 2


# ----------------------------- Phase 4 -------------------------------------
def test_measured_wavelength_matches_analytic():
    """Wavelength read off the curve == 2*pi*10000^(2i/d) (article claim i=6,d=50)."""
    analytic = wavelength(6, 50)
    PE = positional_encoding(600, 50)
    measured = measure_wavelength(PE[:, 12])   # sin column of pair i=6
    assert abs(measured - analytic) / analytic < 0.02


def test_wavelengths_are_geometric_and_span_the_range():
    d = 64
    idx = np.arange(d // 2)
    lam = wavelength(idx, d)
    ratios = lam[1:] / lam[:-1]
    assert np.allclose(ratios, ratios[0])                  # constant ratio
    assert np.isclose(lam[0], 2 * np.pi)                   # seconds hand
    assert np.isclose(lam[-1], 2 * np.pi * 10000 ** ((d - 2) / d))  # hour hand


def test_every_position_is_uniquely_named():
    """The clock-hand tuple is unique: no two positions share an encoding."""
    PE = positional_encoding(256, 64)
    sq = np.sum((PE[:, None, :] - PE[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(sq, np.inf)
    assert np.sqrt(sq.min()) > 1e-6


# ----------------------------- Phase 5 -------------------------------------
def test_M_k_is_position_independent_and_generalizes():
    """One matrix fitted on early positions maps EVERY position+k (held-out)."""
    d, L, k = 16, 80, 5
    PE = positional_encoding(L, d)
    n_fit = 2 * d
    M = solve_M(PE, k, n_fit)
    held_out = max(np.linalg.norm(M @ PE[p] - PE[p + k])
                   for p in range(n_fit, L - k))
    assert held_out < 1e-9


def test_M_k_equals_analytic_rotation():
    d, k = 16, 5
    PE = positional_encoding(80, d)
    M = solve_M(PE, k, 2 * d)
    assert np.allclose(M, analytic_M(d, k), atol=1e-8)


def test_M_k_is_a_proper_rotation():
    d, k = 16, 5
    M = analytic_M(d, k)
    assert np.allclose(M @ M.T, np.eye(d), atol=1e-12)   # orthogonal
    assert np.isclose(np.linalg.det(M), 1.0)             # det +1


def test_rotation_block_depends_only_on_offset():
    """Same omega, same k -> same block, regardless of any base position."""
    omega = 0.3
    assert np.allclose(rotation_block(omega, 7), rotation_block(omega, 7))
    # advancing by k then by -k returns identity
    assert np.allclose(rotation_block(omega, 7) @ rotation_block(omega, -7),
                       np.eye(2))


def test_dot_product_depends_only_on_offset():
    """PE(a)·PE(a+delta) is identical for every base a; equals sum_i cos(w_i d)."""
    d, L = 16, 80
    PE = positional_encoding(L, d)
    bases = [0, 10, 20, 40]
    offsets, curves = dot_vs_offset(PE, bases, max_offset=L - max(bases))
    stacked = np.vstack([curves[a] for a in bases])
    assert stacked.std(axis=0).max() < 1e-9
    omegas = div_terms(d)
    analytic = np.array([np.sum(np.cos(omegas * dlt)) for dlt in offsets])
    assert np.allclose(curves[0], analytic, atol=1e-8)


# ----------------------------- Phase 6 -------------------------------------
def _embed_setup(seed=7, d=16, vocab=6):
    rng = np.random.default_rng(seed)
    E = rng.standard_normal((vocab, d))
    Wq = rng.standard_normal((d, d))
    Wk = rng.standard_normal((d, d))
    Wv = rng.standard_normal((d, d))
    return E, Wq, Wk, Wv


def test_without_pe_attention_stays_order_blind():
    E, Wq, Wk, Wv = _embed_setup()
    ids = np.array([1, 2, 3])
    perm = np.array([2, 1, 0])
    out = attention(encode(ids, E, with_pe=False), Wq, Wk, Wv)
    out_p = attention(encode(ids[perm], E, with_pe=False), Wq, Wk, Wv)
    assert np.allclose(out_p, out[perm])


def test_with_pe_order_changes_output():
    """The heal: adding PE breaks permutation equivariance."""
    E, Wq, Wk, Wv = _embed_setup()
    ids = np.array([1, 2, 3])
    perm = np.array([2, 1, 0])
    out = attention(encode(ids, E, with_pe=True), Wq, Wk, Wv)
    out_p = attention(encode(ids[perm], E, with_pe=True), Wq, Wk, Wv)
    assert not np.allclose(out_p, out[perm])


def test_add_equals_concat_with_tied_weights():
    """Adding is concatenation followed by a weight-tied linear projection."""
    rng = np.random.default_rng(0)
    d = 16
    e, p = rng.standard_normal(d), rng.standard_normal(d)
    W1 = rng.standard_normal((d, d))
    concat_proj = np.hstack([W1, W1]) @ np.concatenate([e, p])
    add_proj = W1 @ (e + p)
    assert np.allclose(concat_proj, add_proj)


def test_embed_is_row_lookup():
    E, *_ = _embed_setup()
    ids = np.array([0, 3, 5])
    assert np.array_equal(embed(ids, E), E[ids])


# ----------------------------- Phase 7 -------------------------------------
def test_pe_at_matches_row_builder_on_overlap():
    assert np.allclose(pe_at(np.arange(50), 64), positional_encoding(50, 64))


def test_pe_finite_and_bounded_far_out():
    PE = pe_at([0, 1000, 50_000, 1_000_000], 64)
    assert np.all(np.isfinite(PE))
    assert np.all(np.abs(PE) <= 1.0 + 1e-9)


def test_relative_rotation_holds_far_beyond_training():
    d, k = 64, 7
    M = analytic_M(d, k)
    for P in (0.0, 100.0, 10_000.0, 1_000_000.0):
        err = np.linalg.norm(M @ pe_at([P], d)[0] - pe_at([P + k], d)[0])
        assert err < 1e-6


def test_learned_table_is_undefined_past_its_length():
    table = learned_table(128, 64)
    assert learned_pe(50, table) is not None
    assert learned_pe(5000, table) is None
    assert np.all(np.isfinite(pe_at([5000], 64)))   # sinusoid still defined


# ----------------------------- Phase 8 -------------------------------------
def test_rope_vectorized_matches_matrix_multiply():
    """Trust anchor: the O(d) pair rotation == the literal R(p) @ x."""
    rng = np.random.default_rng(8)
    d, L = 16, 32
    X = rng.standard_normal((L, d))
    literal = np.vstack([rope_matrix(d, p) @ X[p] for p in range(L)])
    assert np.abs(apply_rope(X) - literal).max() < 1e-12


def test_rope_matrix_is_a_proper_rotation_that_composes():
    """R(0)=I, RᵀR=I, det=+1, and R(a)·R(b) = R(a+b) — the cancellation algebra."""
    d = 16
    assert np.allclose(rope_matrix(d, 0), np.eye(d))
    R5 = rope_matrix(d, 5)
    assert np.allclose(R5 @ R5.T, np.eye(d), atol=1e-12)      # orthogonal
    assert np.isclose(np.linalg.det(R5), 1.0)                 # det +1
    assert np.allclose(rope_matrix(d, 3) @ R5, rope_matrix(d, 8), atol=1e-12)


def test_rope_preserves_norm_but_adding_does_not():
    """A rotation cannot change a vector's length; adding a code can, and does."""
    rng = np.random.default_rng(8)
    d, L = 16, 48
    q = rng.standard_normal(d)
    rope_norms = np.linalg.norm(apply_rope(np.tile(q, (L, 1))), axis=1)
    add_norms = np.linalg.norm(q[None, :] + positional_encoding(L, d), axis=1)
    assert np.allclose(rope_norms, np.linalg.norm(q))
    assert add_norms.std() > 1e-3


def test_rope_score_depends_only_on_the_gap():
    """(R(m)q)·(R(n)k) == qᵀR(n−m)k: same gap, same score, even at position 10,000."""
    rng = np.random.default_rng(8)
    d = 16
    q, k = rng.standard_normal(d), rng.standard_normal(d)
    scores = [apply_rope(q[None, :], [m])[0] @ apply_rope(k[None, :], [n])[0]
              for m, n in [(3, 7), (30, 34), (100, 104), (10_000, 10_004)]]
    assert np.ptp(scores) < 1e-9
    assert np.isclose(scores[0], q @ rope_matrix(d, 4) @ k)   # the closed form


def test_rope_score_matrix_is_toeplitz_and_additive_is_not():
    """The whole phase in one assert: RoPE's score matrix is gap-only, add's isn't."""
    rng = np.random.default_rng(8)
    d, L = 16, 48
    q, k = rng.standard_normal(d), rng.standard_normal(d)
    assert diagonal_spread(rope_score_matrix(q, k, L)).max() < 1e-9
    assert diagonal_spread(additive_score_matrix(q, k, L)).max() > 1e-2


def test_rope_breaks_order_blindness_without_touching_the_input():
    """Phase 0's wound healed by rotating Q/K only — nothing added to the input.

    Swept over seeds on purpose. With unscaled N(0,1) projections this claim is
    seed-fragile: the softmax saturates into a hard argmax and the order effect
    can shrink to ~1e-9, so a single lucky seed proves nothing. `projections()`
    uses the 1/sqrt(d) scaling that keeps the head responsive.
    """
    d, vocab = 16, 6
    ids, perm = np.array([1, 2, 3]), np.array([2, 1, 0])
    for seed in range(5):
        rng = np.random.default_rng(seed)
        E = rng.standard_normal((vocab, d))
        Wq, Wk, Wv = projections(rng, d)
        out = rope_attention(E[ids], Wq, Wk, Wv)
        out_p = rope_attention(E[ids[perm]], Wq, Wk, Wv)
        # order now matters, by a margin that is not numerical noise
        rel = np.abs(out_p - out[perm]).max() / np.abs(out).max()
        assert rel > 1e-2, f"RoPE failed to inject order (seed {seed}, rel {rel:.1e})"
        # the same input through BARE attention is STILL order-blind (Phase 0 holds)
        assert np.allclose(attention(E[ids[perm]], Wq, Wk, Wv),
                           attention(E[ids], Wq, Wk, Wv)[perm])


def test_rope_angle_scaling_is_bounded():
    """Position lives in an angle: feeding p/s (NTK/YaRN) stays finite & norm-safe."""
    rng = np.random.default_rng(8)
    d, L = 16, 192
    q = rng.standard_normal(d)
    squeezed = apply_rope(np.tile(q, (L, 1)), np.arange(L, dtype=float) / 4.0)
    assert np.all(np.isfinite(squeezed))
    assert np.allclose(np.linalg.norm(squeezed, axis=1), np.linalg.norm(q))
