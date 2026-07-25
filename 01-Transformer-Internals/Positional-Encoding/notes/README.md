# positional-encoding-diy

Rediscovering sinusoidal positional encoding from scratch — one runnable
experiment per phase, plain NumPy + matplotlib, every multiplication visible. This
README is the narrative arc; `positional_encoding.md` is the terse build-log and
`positional_encoding.tex` holds the math.

## Run

```bash
pip install -e ".[dev]"
python src/posenc/_00_attention_is_orderless.py    # ... through _08
pytest                                             # 40 green
```

---

## The story, end to end

**0 — The wound.** Bare self-attention is a shopping cart: its output is a
softmax-weighted *average* of value rows, so it knows *what* tokens are present,
never their order. Permute the input → the output just permutes
(`attention(P·X)=P·attention(X)`). "dog bites man" and "man bites dog" are the
same set of vectors. Something must stamp each token with *where* it sits.
→ `_00`, `phase0_attention_is_orderless.png`

![Attention is orderless](../phase0_attention_is_orderless.png)

**1 — The odometer.** Every naive stamp breaks: raw integer position explodes in
**range**; `p/(L-1)` has no stable **meaning** across lengths; one-hot is huge and
has no notion of **near**. The survivor is the **binary counter** — bit `b` flips
every `2^b` steps, a geometric rate ladder that is compact *and* encodes locality.
That's a car odometer. Punchline: a bit's square wave is just `cos(π·p/2^b)`
thresholded → **sinusoids are the smooth binary odometer.**
→ `_01`, `phase1_naive_attempts.png`, `phase1_keystone_binary_vs_sinusoid.png`

![Naive positional-stamp attempts](../phase1_naive_attempts.png)
![Binary counter vs sinusoid](../phase1_keystone_binary_vs_sinusoid.png)

**2 — The real formula.** §3.5 is that odometer in base 10000 with a sin paired
to each cos: `PE(pos,2i)=sin(pos/10000^(2i/d))`, `PE(pos,2i+1)=cos(...)`. Computed
the stable `exp(-2i/d·log10000)` way and proven equal to a literal double loop to
1e-15. Bugs dodged: integer division (collapses the ladder), the power form
(overflow), odd `d` (breaks pairing). Even/odd dims **share a frequency** because
they're the two coordinates of one rotating clock hand.
→ `_02`, `phase2_sinusoidal.png`

![Sinusoidal positional encoding](../phase2_sinusoidal.png)

**3 — The famous heatmap.** Plot it: low dims = fast stripes, high dims = slow
gradients. Threshold it (`sign`) and the binary odometer literally reappears,
matching the Phase-1 counter. The heatmap is the odometer in a smooth costume.
→ `_03`, `phase3_heatmap.png`

![The famous positional-encoding heatmap](../phase3_heatmap.png)

**4 — The wavelength ladder.** Each dim is a clock hand; wavelengths climb
geometrically from `2π` (seconds hand, fine local resolution) to `10000·2π` (hour
hand, global position). No single hand names the time; the tuple does, uniquely.
Article claim `i=6, d=50 → λ≈57.3` verified off the raw curve.
→ `_04`, `phase4_wavelength_ladder.png`

![The wavelength ladder](../phase4_wavelength_ladder.png)

**5 — Shift is a rotation (the core).** Moving `p→p+k` spins each hand by a fixed
angle `ωk` that **doesn't depend on p**: `PE(p+k)=M(k)·PE(p)`, a block-diagonal
rotation recovered from data and shown to map held-out positions to 1e-15.
Consequence: `PE(a)·PE(b)=Σ cos(ωᵢ(a−b))` — a function of the **gap alone**. Plot
dot-vs-offset for many base positions and they collapse onto one curve. *This* is
why it had to be sin/cos: relative position becomes a plain, position-independent
dot product.
→ `_05`, `phase5_relative_position.png`, `positional_encoding.tex §Phase 5`

![Shift is a rotation — relative position](../phase5_relative_position.png)

**6 — Added, not concatenated.** `X = token_emb + PE`. Feed Phase-0 attention and
permuting tokens now changes the output — wound healed. We add (not concat)
because add = concat with the content/position projections tied (`W₁=W₂`), and
attention's first linear map can separate them again — so sharing the space is
free while concat would widen every matrix. Works because bounded sinusoids match
the embedding scale (informs, doesn't bulldoze). RoPE instead rotates Q/K by
`M(pos)` directly.
→ `_06`, `phase6_add_not_concat.png`

![Added, not concatenated](../phase6_add_not_concat.png)

**7 — Extrapolation.** No `L` in the formula: `PE` is a function, evaluable at
position 1,000,000 as cheaply as at 3, bounded and smooth. A learned table just
ends at `max_len`. And the Phase-5 rotation holds arbitrarily far out, so relative
geometry learned near training lengths stays valid. A ruler you keep unrolling.
→ `_07`, `phase7_extrapolation.png`

![Extrapolation beyond training length](../phase7_extrapolation.png)

**8 — RoPE: rotate, don't add (what modern LLMs actually use).** Adding PE
(Phase 6) leaks absolute position: the score `(e_a+PE(m))·(e_b+PE(n))` has two
cross terms in raw `m` and `n`, and only *one* of its four terms is the gap-only
prize from Phase 5. RoPE keeps the input pure content and instead rotates the
**query and key** by the same Phase-5 matrix: `q_m=R(m)q`, `k_n=R(n)k`. Because
rotations compose and `R(m)ᵀR(n)=R(n−m)`, the score becomes `qᵀR(n−m)k` — absolute
`m,n` cancel *algebraically*, not approximately. Verified: the score at gap 4 is
identical at slots (3,7) and (10000,10004); the score matrix is Toeplitz to 1e-15
where the additive one spreads by 3.2; and `‖R(p)q‖=‖q‖` exactly, so it can never
bulldoze content. Position now lives in an angle, so context length is one knob
(feed `p/s` → NTK/YaRN). Used in Llama, Mistral, Qwen, Gemma. Applied to Q and K
only, never V. (Watch the softmax scale: unscaled `N(0,1)` projections saturate
the head into a hard argmax and hide the effect — `projections()` uses `1/√d`.)
→ `_08`, `phase8_rope.png`

![RoPE: rotate, don't add](../phase8_rope.png)

---

## The one sentence
Sinusoidal positional encoding is a **smooth binary odometer of clock hands** whose
defining gift is that **a shift in position is a rotation** — making relative
distance a position-independent dot product — added into the embedding because that
costs nothing, and extrapolating because it's a closed-form function, not a table.
