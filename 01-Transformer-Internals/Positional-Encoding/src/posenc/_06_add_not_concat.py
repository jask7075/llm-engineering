"""
Phase 6 — Added, not concatenated: closing the wound from Phase 0.

THE WHY:
Phase 0 proved bare attention is a shopping cart — it sees the SET of tokens, not
their order. Now we hand each token its slot stamp by ADDING the positional
encoding straight onto the token embedding, elementwise, in the same vector. Feed
that into the very same attention and the magic from Phase 0 breaks in the good
way: permute the words and the output genuinely changes — "dog bites man" and
"man bites dog" are finally different to the model. Why ADD into the same space
instead of gluing a separate position vector on the side (concatenate)? Because
the first thing attention does is a learned linear map, and a linear map can pull
content and position back apart if it wants — so sharing the space costs nothing
in expressivity while saving every downstream matrix from growing wider. This is
also why Phase 1 insisted the code stay bounded in [-1, 1]: a token embedding and
a sinusoid sit at the same scale, so adding informs the vector instead of
bulldozing it (the failure of raw-integer position).

Run me:
    python src/posenc/_06_add_not_concat.py
"""

import numpy as np
import matplotlib.pyplot as plt

try:
    from ._00_attention_is_orderless import attention
    from ._02_sinusoidal import positional_encoding
except ImportError:
    from _00_attention_is_orderless import attention
    from _02_sinusoidal import positional_encoding


def embed(ids, E):
    """Toy token embedding = a row lookup. ids -> their learned vectors.

    This is the from-scratch stand-in for nn.Embedding: a (vocab, d) table where
    row t is token t's vector. No magic — indexing a matrix.
    """
    return E[ids]


def encode(ids, E, with_pe=True):
    """Build the model input: token embeddings (+ positional encoding).

    The whole phase lives in the `+`: token meaning and slot identity are summed
    into ONE d-dimensional vector. Positions are tied to SLOTS (0,1,2,...), not to
    tokens, so reordering the words leaves the PE in place and changes the sum.
    """
    X = embed(ids, E)
    if with_pe:
        X = X + positional_encoding(len(ids), E.shape[1])
    return X


def main():
    rng = np.random.default_rng(7)
    d, vocab = 16, 6
    E = rng.standard_normal((vocab, d))                # toy embedding table
    Wq = rng.standard_normal((d, d))
    Wk = rng.standard_normal((d, d))
    Wv = rng.standard_normal((d, d))

    # A tiny lexicon so the demo reads like language.
    THE, DOG, BITES, MAN, A, CAT = range(vocab)
    sent = np.array([DOG, BITES, MAN])                 # "dog bites man"
    perm = np.array([2, 1, 0])                         # reverse -> "man bites dog"
    sent_perm = sent[perm]

    # ---- WITHOUT PE: re-confirm Phase 0 — still a set operation ---------------
    out_nopos = attention(encode(sent, E, with_pe=False), Wq, Wk, Wv)
    out_nopos_perm = attention(encode(sent_perm, E, with_pe=False), Wq, Wk, Wv)
    # FALSIFIABLE CHECK #1: no PE -> permuting tokens just permutes the output.
    assert np.allclose(out_nopos_perm, out_nopos[perm]), "expected order-blindness"

    # ---- WITH PE: the wound is healed ----------------------------------------
    out_pos = attention(encode(sent, E, with_pe=True), Wq, Wk, Wv)
    out_pos_perm = attention(encode(sent_perm, E, with_pe=True), Wq, Wk, Wv)
    # FALSIFIABLE CHECK #2: with PE, the permuted run is NO LONGER a reshuffle.
    # If adding PE failed to inject order, this would still be a clean permutation.
    assert not np.allclose(out_pos_perm, out_pos[perm]), "PE failed to inject order"

    # "dog bites man" vs "man bites dog": same tokens, different MEANING now.
    # As a SET the outputs differ with PE but matched without it.
    set_same_nopos = np.allclose(np.sort(out_nopos, 0), np.sort(out_nopos_perm, 0))
    set_same_pos = np.allclose(np.sort(out_pos, 0), np.sort(out_pos_perm, 0))
    assert set_same_nopos and not set_same_pos

    # ---- WHY ADD IS A SPECIAL CASE OF CONCAT (the expressivity argument) ------
    # Concatenate then project: W·[e; p] = W1·e + W2·p. Tie W1 = W2 and it equals
    # W1·(e + p) — i.e. ADDING then projecting. So "add" = "concat with the
    # content and position projections shared". Since attention's first move is a
    # learned linear map, it can split them again if useful — concat buys
    # flexibility we usually don't need, at the cost of wider matrices everywhere.
    e, p = embed(sent, E)[0], positional_encoding(3, d)[0]
    W1 = rng.standard_normal((d, d))
    concat_then_project = np.hstack([W1, W1]) @ np.concatenate([e, p])
    add_then_project = W1 @ (e + p)
    assert np.allclose(concat_then_project, add_then_project), "add != tied concat"

    # ---- SCALE BALANCE: neither term swamps the other (recall Phase 1) --------
    tok_norm = np.linalg.norm(embed(sent, E), axis=1).mean()
    pe_norm = np.linalg.norm(positional_encoding(3, d), axis=1).mean()

    print(f"NO PE : permuting tokens just permutes output: "
          f"{np.allclose(out_nopos_perm, out_nopos[perm])}  (set operation)")
    print(f"WITH PE: permuted output is a clean reshuffle?  "
          f"{np.allclose(out_pos_perm, out_pos[perm])}  -> order now matters")
    print(f"'dog bites man' vs 'man bites dog' identical as a set: "
          f"no-PE={set_same_nopos}, with-PE={set_same_pos}")
    print(f"add == concat-with-tied-weights: {np.allclose(concat_then_project, add_then_project)}")
    print(f"scale balance: |token emb|~{tok_norm:.2f}, |PE|~{pe_norm:.2f} "
          f"(comparable -> add informs, doesn't bulldoze)")

    # ---- VISUALIZATION --------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)

    d0 = np.abs(out_nopos_perm - out_nopos[perm])
    im0 = ax[0].imshow(d0, cmap="magma", aspect="auto", vmin=0)
    ax[0].set_title("NO PE: |perm output − reshuffle|\n≈ 0 (order-blind, Phase 0)")
    ax[0].set_xlabel("dimension"); ax[0].set_ylabel("token row")
    fig.colorbar(im0, ax=ax[0], fraction=0.046)

    d1 = np.abs(out_pos_perm - out_pos[perm])
    im1 = ax[1].imshow(d1, cmap="magma", aspect="auto", vmin=0)
    ax[1].set_title("WITH PE: |perm output − reshuffle|\n> 0 (order now changes it)")
    ax[1].set_xlabel("dimension"); ax[1].set_ylabel("token row")
    fig.colorbar(im1, ax=ax[1], fraction=0.046)

    # scale balance per position: token-embedding norm vs PE norm
    pos = np.arange(8)
    tok_norms = np.linalg.norm(E[rng.integers(0, vocab, 8)], axis=1)
    pe_norms = np.linalg.norm(positional_encoding(8, d), axis=1)
    width = 0.4
    ax[2].bar(pos - width / 2, tok_norms, width, label="token emb ‖·‖")
    ax[2].bar(pos + width / 2, pe_norms, width, label="PE ‖·‖")
    ax[2].set_title("scale balance: comparable magnitudes\n(why bounded sinusoids)")
    ax[2].set_xlabel("position"); ax[2].set_ylabel("vector norm")
    ax[2].legend(fontsize=8)

    fig.suptitle("Phase 6: PE is ADDED into the embedding — the wound is healed")
    fig.savefig("phase6_add_not_concat.png", dpi=120)
    print("saved phase6_add_not_concat.png")
    plt.show()


if __name__ == "__main__":
    main()
