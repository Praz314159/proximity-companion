"""Gate: the windowed-recurrence lemma.

The lemma: for every codeword f in the list of a word w, the syndrome
functional annihilates the shifted space gbar_f * P_{<= a_f - r},
where gbar_f is the generating polynomial of the non-agreement set --
equivalently, the syndrome sequence satisfies the linear recurrence
with characteristic polynomial gbar_f on a window of length a_f - k.

This gate checks every annihilation identity (all listed codewords,
all window offsets, monomial basis) at (16, 7, 9) on three words
chosen to cover the lemma's regimes:

  - the sign-flip extremizer (the classified family, L = 18),
  - the inverse-law family peak (L = 10, the low-recurrence-order
    solution branch),
  - the top word at t = 8 (the rung: a_f = r, zero-length window
    edge case, L = 810).

The monomial basis makes this a test of the spanning conclusion
(Lemma 1 + Lemma 2), not just the trivial per-subset vanishing.

Lemma 3 (the private-point bound) is asserted; the total private-
point count of the known heavy lists (measured zero, maximal
clustering) is printed as a measurement and does not affect the
exit status.

The lemmas live in a working note, not the mainline; the gate is
their standing verification.
"""

GATE = {
    "labels": ["splice:windowed-recurrence"],
    "notes": "windowed-recurrence lemma at (16,7,9): syndrome functional "
             "annihilates gbar_f * P_{<= a_f - r} for every listed "
             "codeword, all window offsets, monomial basis, on the sign- "
             "flip extremizer, inverse-law peak, and top word",
    "status": "FRONTIER",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": ["vanish.subgroup", "vanish.VsSpace", "vanish.top_word", "vanish.list_decode"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_windowed_recurrence.py",
}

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


def private_points(dom, word, t):
    """Per-codeword (a_f, private-point) profile of the list — the
    Lemma 3 instrument. A point is private to f when no other listed
    agreement set contains it."""
    lst = vanish.list_decode(P, dom, K, [int(x) for x in word], t)
    sets = [frozenset(i for i in range(S)
                      if int(f[i]) == int(word[i]) % P) for f in lst]
    prof = []
    for i, A in enumerate(sets):
        others = frozenset().union(
            *(B for j, B in enumerate(sets) if j != i)) \
            if len(sets) > 1 else frozenset()
        prof.append((len(A), len(A - others)))
    return prof


def check_private(dom, word, t, label):
    prof = private_points(dom, word, t)
    spread = sum(1 for a, p in prof if p >= a - K)
    bound = (S - K - 1) // 2
    assert spread <= bound, f"{label}: {spread} spread > bound {bound}"
    total_priv = sum(p for _, p in prof)
    print(f"  {label}: L = {len(prof)}, spread codewords {spread} "
          f"(bound {bound}), total private points {total_priv}")
    return total_priv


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

    # Lemma 3: the private-point bound (asserted inside check_private)
    priv = check_private(dom, flip, T, "private points: sign-flip")
    priv += check_private(dom, w, T, "private points: inverse-law")
    # measured, not gated: total private points on the known heavy
    # lists (zero = maximal clustering)
    print(f"  measured: total private points on the heavy lists = {priv}"
          + (" (maximally clustered)" if priv == 0 else ""))
    print(f"GATE PASS ({n} identities + Lemma 3 bound)")


if __name__ == "__main__":
    main()
