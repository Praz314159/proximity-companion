"""Gate: the windowed-recurrence lemma (WINDOWED-RECURRENCE-2026-08-04).

The lemma: for every codeword f in the list of a word w, the syndrome
functional annihilates the shifted space gbar_f * P_{<= a_f - r},
where gbar_f is the generating polynomial of the non-agreement set --
equivalently, the syndrome sequence satisfies the linear recurrence
with characteristic polynomial gbar_f on a window of length a_f - k.

This gate checks every annihilation identity (all listed codewords,
all window offsets, monomial basis) at (16, 7, 9) on three words
chosen to cover the lemma's regimes:

  - the sign-flip extremizer (the classified family, L = 18),
  - the inverse-law family peak (the 2026-08-04 discovery, L = 10,
    the low-recurrence-order solution branch),
  - the top word at t = 8 (the rung: a_f = r, zero-length window
    edge case, L = 810).

The monomial basis makes this a test of the SPANNING conclusion
(Lemma 1 + Lemma 2), not just the trivial per-subset vanishing.

Status: PROVEN + GATED (statement and proof in the note; conventions
pinned here).
"""
import vanish

P, S, K, R, T = 65537, 16, 7, 8, 9


def econv(points):
    """Coefficients of prod (1 + y z) over the set — the raw
    elementary symmetric vector, the vs.rs pairing convention."""
    e = [1]
    for y in points:
        e = [(e[i] if i < len(e) else 0)
             + (y * e[i - 1] if i >= 1 else 0)
             for i in range(len(e) + 1)]
        e = [x % P for x in e]
    return e


def check(vs, dom, word, t, label):
    b = list(map(int, vs.syndrome([int(x) for x in word])))
    lst = vanish.list_decode(P, dom, K, [int(x) for x in word], t)
    checked = 0
    for f in lst:
        agree = [i for i in range(S) if int(f[i]) == int(word[i]) % P]
        a_f = len(agree)
        comp = [dom[i] for i in range(S) if i not in agree]
        e_comp = econv(comp)
        for i in range(a_f - R + 1):
            g = [0] * i + e_comp
            g += [0] * (len(b) - len(g))
            val = sum(bl * gl for bl, gl in zip(b, g)) % P
            assert val == 0, \
                f"{label}: a_f={a_f}, offset {i}: B = {val} != 0"
            checked += 1
    print(f"  {label}: L = {lst.shape[0]}, {checked} annihilation "
          f"identities PASS")
    return checked


def main():
    dom = list(vanish.subgroup(P, S))
    vs = vanish.VsSpace(P, S, K)

    flip = [(pow(x, 7, P) + pow(x, 15, P)) % P for x in dom]
    flip[0] = (flip[0] - 4) % P
    flip[8] = (flip[8] + 4) % P
    n = check(vs, dom, flip, T, "sign-flip extremizer, t=9")

    w = list(map(int, vanish.top_word(P, S, R, 0)))
    w[0] = (w[0] - 4 * pow(dom[0], P - 2, P)) % P
    w[2] = (w[2] - 4 * pow(dom[2], P - 2, P)) % P
    n += check(vs, dom, w, T, "inverse-law peak (m=4,-,v2=1), t=9")

    top = list(map(int, vanish.top_word(P, S, R, 12)))
    n += check(vs, dom, top, 8, "top word, t=8 (a_f = r edge)")

    assert n == 870, f"work counter: {n} != 870"
    print(f"GATE PASS ({n} identities)")


if __name__ == "__main__":
    main()
