#!/usr/bin/env python3
r"""Gate: the address law, certified (streamlined notes v2, ch. 5 §5.3).

The theorem (eng:addresslaw) generates the atom-address table at every
level from three rules: the fold recursion (eng:fold), the orbit formula
(eng:monomial + eng:cocycle), and the explicit seed (eng:seed). This gate
regenerates the table from the rules alone, in exact rational arithmetic,
and asserts it against two independent authorities:

  A1  vanish.foldunit_alpha_certificate — the library's certified tables
      (interval-arithmetic residuals below the Voutier height gap, torsion
      pinned by two split-prime cameras), at every working level;
  A2  a least-squares solve in the complex log embedding (independent
      floating arithmetic), at s = 16 and 32;
  A3  the denominator law (eng:denominator): every row's denominators
      divide max(1, ord(zeta^j)/8);
  A4  the worked s = 16 table printed in the notes, pinned verbatim;
  A5  the orbit walk closes: the cocycle partial sums return to the zero
      address after ord(3) = s/4 steps.
  M (mutation): a corrupted address row fails the certificate compare
      (A1's own predicate); a bad denominator fails the denominator law
      (A3's own predicate).

A successful run IS the proof of the table identity at these levels
(certification, not spot-check): the law and the certificate are derived
by disjoint routes and compared exactly. Hardened standard.
"""

GATE = {
    "labels": ["eng:addresslaw", "eng:denominator",
               "eng:fold", "eng:monomial", "eng:cocycle", "eng:seed"],
    "notes": "v2 ch.5 sec 5.3 (The Address Law)",
    "status": "CERTIFIED",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": ["vanish.foldunit_alpha_certificate"],
    "supersedes": [],
    "regenerate": "python3 gates/ch5_engine/gate_eng_addresslaw.py",
}

import sys
from fractions import Fraction as F
from math import gcd

LEVELS = [16, 32, 64, 128]


def sigma_star(s, m, vec):
    """The signed permutation sigma_m^* on addresses (eng:monomial)."""
    dim = s // 4 - 1
    out = [F(0)] * dim
    for c in range(1, dim + 1):
        e = (m * c) % s
        ep = min(e, s - e)
        cs, eps = (ep, 1) if ep < s // 4 else (s // 2 - ep, -1)
        out[cs - 1] += eps * vec[c - 1]
    return out


def law_table(s):
    """The address table generated from the theorem's three rules.
    Returns {j: tuple of Fractions (basis c = 1..s/4-1)} for j = 1..s-1."""
    n = s.bit_length() - 1
    dim = s // 4 - 1
    if s == 8:
        tab = {1: (F(0),), 3: (F(1),), 5: (F(1),), 7: (F(0),)}
        for j in range(1, 4):                      # degenerate fold: nu'*delta_1
            tab[2 * j] = (F(gcd(j, 4)),)
        return tab
    half = law_table(s // 2)

    seed = [F(0)] * dim                            # eng:seed
    for a in range(0, n - 2):
        c = 1 << a
        if a <= n - 3 and c <= dim:
            seed[c - 1] = F(1, 1 << min(a + 1, n - 3))
    for a in range(0, n - 3):
        c = 3 << a
        if a <= n - 4 and c <= dim:
            seed[c - 1] = F(-1, 1 << (a + 1))

    sig3 = lambda vec: sigma_star(s, 3, vec)
    tab = {1: tuple([F(0)] * dim), 3: tuple(seed)}
    val, jj = list(seed), 3                        # eng:cocycle partial sums
    for _ in range(2, s // 4 + 1):
        val = [a + b for a, b in zip(sig3(val), seed)]
        jj = (jj * 3) % s
        tab[jj] = tuple(val)
    assert jj == 1 and all(x == 0 for x in tab[1]), "A5 ORBIT WALK DOES NOT CLOSE"
    for j in [j for j in tab if j % 2 == 1]:       # reflection branch
        tab[s - j] = tab[j]

    for j in range(1, s // 2):                     # eng:fold — even rows
        row = [F(0)] * dim
        row[0] = F(gcd(j, s // 2))
        for c in range(1, s // 8):
            row[2 * c - 1] += half[j][c - 1]
        tab[2 * j] = tuple(row)
    return tab


def check_certificate(s, tab):
    """A1: law table == vanish certified table, exactly."""
    import vanish
    denom, alpha, tors, resid, gap = vanish.foldunit_alpha_certificate(s)
    assert resid < gap, f"certificate residual not below height gap at s={s}"
    dim = s // 4 - 1
    for j in range(1, s):
        row = alpha[j - 1]
        for c in range(dim):
            lhs = tab[j][c] * denom
            assert lhs.denominator == 1, f"A1: D*alpha not integral s={s} j={j}"
            assert int(lhs) == row[c], \
                f"A1 MISMATCH s={s} j={j} c={c+1}: law {tab[j][c]} vs cert {row[c]}/{denom}"
    return denom


def check_embedding(s, tab):
    """A2: independent arithmetic — least squares in the log embedding."""
    import numpy as np
    emb = [m for m in range(1, s // 2) if m % 2 == 1]
    def logvec(f):
        out = []
        for m in emb:
            z = np.exp(2j * np.pi * m / s)
            out.append(np.log(abs(f(z))))
        return np.array(out)
    U = np.column_stack([logvec(lambda z, c=c: (1 + z ** c) / (1 - z ** c))
                         for c in range(1, s // 4)])
    for j in range(1, s):
        nu = gcd(j, s)
        b = logvec(lambda z, j=j, nu=nu: (1 - z ** j) / (1 - z) ** nu)
        coef, *_ = np.linalg.lstsq(U, b, rcond=None)
        expect = np.array([float(x) for x in tab[j]])
        assert np.allclose(coef, expect, atol=1e-8), f"A2 MISMATCH s={s} j={j}"
        assert np.linalg.norm(U @ coef - b) < 1e-8, f"A2 RESIDUAL s={s} j={j}"


def check_denominators(s, tab):
    """A3: eng:denominator — denominators divide max(1, ord/8)."""
    for j in range(1, s):
        cap = max(1, (s // gcd(j, s)) // 8)
        for x in tab[j]:
            assert cap % x.denominator == 0, \
                f"A3 DENOMINATOR s={s} j={j}: {x.denominator} does not divide {cap}"


NOTES_S16 = {1: (0,0,0), 2: (1,0,0), 3: (F(1,2),F(1,2),F(-1,2)), 4: (2,1,0),
             5: (F(1,2),F(1,2),F(1,2)), 6: (1,1,0), 7: (1,0,0), 8: (4,2,0),
             9: (1,0,0), 10: (1,1,0), 11: (F(1,2),F(1,2),F(1,2)), 12: (2,1,0),
             13: (F(1,2),F(1,2),F(-1,2)), 14: (1,0,0), 15: (0,0,0)}


def main():
    for s in LEVELS:
        tab = law_table(s)
        assert len(tab) == s - 1 and all(len(r) == s // 4 - 1
                                         for r in tab.values()), \
            f"work counter: table shape s={s}"
        denom = check_certificate(s, tab)
        check_denominators(s, tab)
        if s in (16, 32):
            check_embedding(s, tab)
        extra = " + embedding" if s in (16, 32) else ""
        print(f"  s={s}: law == certificate (D={denom}){extra}; denominator law holds")
    assert len(NOTES_S16) == 15, "work counter: A4 notes rows"
    for j, row in NOTES_S16.items():                          # A4
        assert tuple(F(x) for x in row) == law_table(16)[j], f"A4 NOTES PIN j={j}"
    print("  s=16 worked table from the notes: pinned")

    # M: mutation controls
    def rejects(fn):
        try:
            fn()
        except AssertionError:
            return True
        return False

    tab16 = law_table(16)
    bad_cert = dict(tab16)
    bad_cert[3] = tuple([tab16[3][0] + F(1, 2)] + list(tab16[3][1:]))
    assert rejects(lambda: check_certificate(16, bad_cert)), \
        "M: corrupted address row not rejected by the certificate compare"
    bad_den = dict(tab16)
    bad_den[3] = tuple([F(1, 3)] + list(tab16[3][1:]))
    assert rejects(lambda: check_denominators(16, bad_den)), \
        "M: bad denominator not rejected by the denominator law"
    print("  M: mutation controls live (corrupted address fails the "
          "certificate; bad denominator fails the denominator law)")
    print("gate_eng_addresslaw: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
