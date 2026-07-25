# Positional Encoding — from scratch

> Build log. Terse, illustration-led. One phase per section.

---

## Phase 0 — Attention is order-blind (the wound)

**Picture:** a shopping cart. It knows *what* is in it, never the order you
dropped things in. Bare self-attention is that cart.

**Why it happens:** attention output = `softmax(QKᵀ/√d) · V` = a weighted
*average* of value rows. An average has no slot index in it. Nowhere in the code
does anything read "token #3". So:

```
attention(P · X) = P · attention(attention)X)      # P = any permutation
```

Shuffle the input → output rows shuffle the same way. Same vectors, new
addresses, **zero new information**.

**Consequence to burn in:**
`dog bites man` and `man bites dog` → identical *set* of output vectors →
attention cannot tell them apart.

**Falsifiable check (in `_00`):**
`assert np.allclose(out_perm, out[perm])` — if attention secretly knew order,
scrambling the input would warp output *content*, not just relabel rows, and
this assert would fire. It doesn't. Paired guard:
`assert not np.allclose(out_perm, out)` so it can't pass trivially.

**Plot:** 3 heatmaps — `attention(X)`, `attention(scrambled X)` (= panel 1 with
rows shuffled), and their difference after un-shuffling (flat zero).

→ Positional encoding exists to break this symmetry: stamp each row with *where*
it sits before attention ever sees it.

---

## Phase 1 — Every naive code breaks, except the odometer

**Picture:** a car **odometer**. Good position code = good odometer: bounded
range, same meaning short trip or long, "near" looks near, few wheels cover huge
range. The wheels turn at **geometric** rates (ones every click, tens every 10,
hundreds every 100). That's the whole answer in disguise.

Four attempts, what each one breaks:

| code | fixes | **breaks** |
|------|-------|-----------|
| raw integer `p` | — | **range** — by pos 500 it's 500× the embedding, bulldozes meaning |
| normalized `p/(L-1)` | range | **stability** — slot 5 = 0.56 at L=10 but 0.05 at L=100; no fixed address |
| one-hot | range, stability | **size + locality** — L-dim, and *every* distinct pair is √2 apart → no "near" |
| **binary counter** ✓ | all of the above | nothing — it's the survivor |

**Keystone — the rate-of-flip ladder.** Write each position in binary, LSB in
column 0:
- bit 0 flips every step, bit 1 every 2, bit 2 every 4, … bit `b` every `2**b`.
- low bits = fine resolution, high bits = coarse global position.
- `B = ⌈log₂ L⌉` bits name everything, and nearby positions share high bits →
  **locality for free**. This is the odometer in base 2.

**Punchline:** a binary bit `b` cycles `0→1→0` every `2^(b+1)` steps; the cosine
with that exact period is `cos(π·p/2ᵇ)`. Lay them side by side → **same geometric
frequency ladder, hard edges smoothed into waves**. Sinusoids = continuous
binary odometer. Phase 2 just swaps the base-2 ladder for base-10000.

**Bug flags:**
- normalized: divide by `L-1` not `L` (endpoint), and guard `L=1` (÷0).
- binary: **don't** use `np.unpackbits` — uint8-only (≤256 positions) and
  **big-endian**, which silently mirrors the ladder. Build bits with `(p >> b) & 1`
  so column index == bit index == flip-rate exponent.

**Falsifiable checks (in `_01`):**
- `integer.max() > 50` (range blows up) ·
- `normalized(10)[5] ≠ normalized(100)[5]` (instability) ·
- one-hot off-diagonal distances all `== √2` (no locality) ·
- `np.diff(flips_per_bit(counter)) < 0` everywhere (the ladder strictly halves).
If any of these passed-when-it-shouldn't, the odometer story would be wrong.

**Plots:** `phase1_naive_attempts.png` (4 panels: explosion, ambiguity,
flat-distance one-hot, binary ladder) and
`phase1_keystone_binary_vs_sinusoid.png` (binary vs `cos(π·p/2ᵇ)`, side by side).

---

## Phase 2 — The real §3.5 formula, implemented stably

The paper = Phase-1 odometer with two cosmetic edits: base **10000** (not 2), and
a **sin paired with a cos** per frequency.

```
PE(pos, 2i)   = sin( pos / 10000^(2i/d) )
PE(pos, 2i+1) = cos( pos / 10000^(2i/d) )
```

**Stable computation — work in exp/log, never the raw power:**
```
freq_i = 1 / 10000^(2i/d) = exp( -(2i/d) · log 10000 )      # exp-of-log idiom
exponent = arange(0, d, 2) / d        # = [0,2,4,…]/d, kept in FLOAT
```

**Why even/odd dims share a frequency** (the bit that matters later): dims `2i`
and `2i+1` are not two frequencies — they're the two coordinates `(sin θ, cos θ)`
of ONE clock hand at `θ = pos·freq_i`. Spending a pair on one rotating hand (not
two scalars) is exactly what makes "shift pos" = "rotate" in Phase 5. Proof:
`sin²+cos² = 1` for every pair (asserted).

**Bug flags (all three demonstrated, not just named):**
1. **Integer division** in the exponent: `2i//d == 0` for all `2i<d` → every
   frequency collapses to `10000⁰ = 1`, the ladder flattens, columns become
   duplicates. `phase2_sinusoidal.png` panel 3 shows the collapse. Fix: float.
2. **Overflow / power form:** prefer `exp(-x·log n)` over `pos/n**(…)`; same
   value, no giant intermediate. (Proven equal to the loop @ <1e-12.)
3. **Odd `d_model`:** breaks the pairing (one dangling dim). We `raise`, not
   truncate.

**Falsifiable checks (in `_02`):**
- vectorized == literal double loop, max abs err `< 1e-12` (trust anchor) ·
- every sin/cos pair unit-norm (the pairing) ·
- `PE[0]` = sin0/cos0 = 0s on evens, 1s on odds ·
- `div_terms` strictly decreasing with **constant ratio** (geometric).

**Plot:** `phase2_sinusoidal.png` — frequency ladder (straight log line =
geometric), correct PE, and the integer-bug PE side by side.

---

## Phase 3 — The famous heatmap (the ladder, seen)

Plot positions ↓ rows, dimensions → columns. The picture you can't unsee:

- **left edge (low dims)** = fine **barcode of fast stripes** (short wavelength)
- **right edge (high dims)** = slow, lazy **gradients** (long wavelength, ~const
  over the sequence because λ ≫ L)

This *is* the Phase-1 fast→slow rate ladder, smoothed. To prove it: **take the
sign** of the heatmap. `sign(sin)` is a square wave = a bit. The binary odometer
literally reappears (panel 2), and it lines up with the actual Phase-1 binary
counter (panel 3). **Famous heatmap = binary counter in a smooth costume.**

**Make the vibe a number** — `zero_crossings(column)` is the sinusoid's
`flips_per_bit`: how many times a dimension crosses zero down the sequence.
Analytic rate: `sin(ω·p)` crosses `~ ω·L/π` times.

**Falsifiable checks (in `_03`):**
- crossings **non-increasing** across dims, and `dim0 ≫ dim_last` (ladder is
  real, not a vibe) ·
- fastest dim crossings ≈ `L/π` within ±2 (picture matches formula) ·
- `sign(PE)` flip-ladder preserves the same fast→slow order (odometer recovered).

**Plot:** `phase3_heatmap.png` — PE heatmap · `sign(PE)` · Phase-1 binary counter,
side by side.

---

## Phase 4 — The wavelength ladder (a bank of clock hands)

**Picture:** a **clock**. Seconds hand = fast, fine, tells nearby instants apart
but useless for the date. Hour hand = slow, global, useless for seconds. No
single hand names the time; the **tuple of all hands** does, uniquely. PE = a
bank of such hands.

```
λ_i = 2π · 10000^(2i/d)      # wavelength of pair i
     2π   (i=0, seconds hand)  →   2π·10000  (i=d/2−1, hour hand)
```
Geometric: each adjacent λ multiplies by a **constant ratio**.

**Verified article claim** — pair `i=6, d=50`:
`λ = 2π·10000^(12/50) ≈ 57.3` positions. Measured straight off the curve (zero-
crossing spacing, linearly interpolated) → **matches within 2%**. The formula and
the picture are the same object.

**Why uniqueness matters:** like clock hands, the *combination* pins down position
even though each hand alone is periodic/ambiguous. Checked: min distance between
any two of 256 position rows is `> 0` → every position uniquely named.

**Falsifiable checks (in `_04`):**
- measured λ(i=6,d=50) ≈ analytic within 2% (curve == formula) ·
- adjacent wavelength ratios all equal (geometric) ·
- λ span is exactly `2π → 2π·10000^((d−2)/d)` (seconds → hour) ·
- all position encodings distinct (hands name a unique instant).

**Plot:** `phase4_wavelength_ladder.png` — a few dims as curves (fast→slow) · the
wavelength ladder as a straight log line.

---

## Phase 5 — Shift is a rotation (THE core, the reason the paper chose this)

**Picture:** turn a clock forward 15 minutes. Every hand advances by the same
angle no matter the current time — "15 minutes later" looks identical at 3:00 and
9:00. Relative time is baked into the geometry.

**The pair = a clock hand** `[sin ωp, cos ωp]`. Angle addition ⇒ moving p→p+k
spins it by a **fixed angle ωk that doesn't depend on p**:
```
PE(p+k) = M(k) · PE(p)
M_ω(k) = [[ cos ωk,  sin ωk],
          [-sin ωk,  cos ωk]]      # k and ω only — no p
```
Full `M(k)` = block-diagonal stack of these 2×2 rotations → **orthogonal, det=1**.
One linear map, same for every p.

**Proven from DATA, not the formula:** fit a single matrix on positions 0–31, it
maps positions 32–74 (never seen) with error `< 1e-9`. A position-dependent
relationship could never generalize like that. Recovered M = analytic rotation.

**The payoff (why attention can read distance):**
```
PE(a)·PE(b) = Σᵢ [sin ωᵢa·sin ωᵢb + cos ωᵢa·cos ωᵢb] = Σᵢ cos(ωᵢ(a−b))
```
**A function of the gap a−b alone.** Plot dot-product vs offset for several base
positions → they **collapse onto one curve**, peaked at δ=0, decaying with |δ|. A
distance kernel, available as a plain dot product, identical at the start or end
of the sequence. (Raw PE·PE is *exactly* offset-dependent; with learned `W_Q,W_K`
in between it becomes "mainly" — but that relative structure is the gift.)

**Falsifiable checks (in `_05`):**
- M fit on 0–31 maps held-out 32–74 with err `<1e-9` (position-independent) ·
- recovered M == analytic rotation, `M Mᵀ=I`, `det=1` ·
- dot product spread across base positions `<1e-9` (depends only on offset) ·
- dot product == `Σ cos(ωᵢδ)`.

**Plot:** `phase5_relative_position.png` — dot-vs-offset curves collapsing onto
one · `M(k)` heatmap showing the block-diagonal rotation structure. *(Math note:
`positional_encoding.tex` §Phase 5.)*

---

## Phase 6 — Added, not concatenated (the wound, healed)

Stamp each token with its slot by **adding** PE onto the embedding, same vector:
```
X = token_embedding(ids) + PE(seq_len, d)     # elementwise, positions tied to SLOTS
```
Feed into the Phase-0 attention → permuting words now **changes** the output.
"dog bites man" ≠ "man bites dog" at last. (No-PE: outputs identical as a set.
With-PE: different.)

**Why add, not concatenate?**
- Concat then project: `W·[e;p] = W₁e + W₂p`. **Tie `W₁=W₂`** ⇒ `W₁(e+p)` = add
  then project. So **add = concat with content/position projections shared**
  (verified: `hstack([W1,W1])@concat([e,p]) == W1@(e+p)`).
- Attention's first move is a learned linear map, so it can pull content and
  position back apart if useful → sharing the space costs ~no expressivity.
- Concat would **widen every downstream matrix** (more params/compute) and freeze
  a fixed position budget regardless of need. Add keeps `d` and rides the
  additive residual stream.

**Scale tie-back to Phase 1:** token emb and PE sit at comparable norms (sinusoid
bounded in [−1,1]), so adding **informs** rather than **bulldozes** — exactly the
failure raw-integer position had.

**RoPE (one paragraph, no rabbit hole):** instead of *adding* a position vector,
RoPE *rotates* the query/key vectors by the position-dependent angle — it applies
the Phase-5 rotation `M(pos)` directly to `q` and `k` inside attention. Then
`q_a·k_b` is a function of `a−b` **by construction**, relative position is exact,
nothing is spent in the residual stream, and it extrapolates better. Same rotation
idea as Phase 5, applied to content instead of to a side-channel encoding.

**Falsifiable checks (in `_06`):**
- no-PE: permuted output == reshuffle (still order-blind) ·
- with-PE: permuted output ≠ reshuffle (order injected) ·
- sentence pair identical-as-set without PE, different with PE ·
- `add == concat-with-tied-weights` exactly.

**Plot:** `phase6_add_not_concat.png` — |perm−reshuffle| with/without PE (zero vs
nonzero) · token-vs-PE norm balance.

---

## Phase 7 — Extrapolation: a function, not a table

**There is no `L` in the §3.5 formula.** `PE(pos)` is a closed form evaluated one
position at a time — position 1,000,000 costs the same as position 3. A **learned**
positional embedding is a finite table (one row per slot up to `max_len`); ask it
for a slot past the table and it has *nothing* — the row was never trained.

That's the paper's stated reason for sinusoids: *"may allow the model to
extrapolate to sequence lengths longer than those encountered during training."*
And it's deeper than "the values exist": the **Phase-5 rotation still holds
anywhere** — `PE(P+k)=M(k)PE(P)` at `P=1,000,000` exactly as at `P=0` — so the
relative geometry learned near training lengths stays valid arbitrarily far out.
A ruler you keep unrolling vs a ruler that ends.

**Falsifiable checks (in `_07`):**
- `PE` finite & bounded in [−1,1] up to position 1e6 (no overflow/NaN) ·
- adjacent positions stay close near 1e6 (smooth, no jumps) ·
- `‖M(k)PE(P) − PE(P+k)‖ < 1e-6` at `P` up to 1e6 (relative geometry survives) ·
- learned table = `None` past `max_len`, sinusoid still defined.

**Plot:** `phase7_extrapolation.png` — a dim over 0..50,000 (smooth, bounded) ·
function-vs-table past the training cutoff · rotation error ~0 at every scale.

---

## The arc in one breath
order-blind attention (P0) → naive codes fail, binary odometer survives (P1) →
sinusoid = smooth base-10000 odometer (P2) → seen as the famous heatmap (P3) →
read as a wavelength ladder of clock hands (P4) → **shift = rotation ⇒ dot product
encodes relative distance (P5, the core)** → added (not concatenated) into the
embedding to heal P0 (P6) → and because it's a closed form, it extrapolates (P7).
