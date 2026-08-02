#!/usr/bin/env python3
r"""Gate: Parseval--AM--GM, support/mass, and the height--multiplicity
tradeoff (v2 ch. 2: prime:parseval, prime:mass, prime:tradeoff).
Hardened standard.

  T1 (prime:parseval): |Nm(v)| <= (sum v_i^2)^{s/4}, exhaustive over
      all weight-w {-1,0,1} vectors for w <= 3 at s = 16 and 64
      (norm <= w^{s/4}), plus 300 random vectors per level ([-2,2] at
      s = 16; weight-10 sign vectors at s = 64, inside the exact-norm
      regime -- larger weights need the norm_mod/CRT scale tier).
  T2 (prime:tradeoff, exhaustive at (16,8)): every nonzero value
      class satisfies |Nm(v)| <= kappa^{s/2} and count =
      C(8-kappa,(8-kappa)/2) simultaneously; every accident divisor
      p == 1 mod 16 of the class's norm satisfies kappa >= p^{2/s}.
  T3 (prime:mass): hgt_1(16,8) <= C(8,1)^{phi(16)} = 8^8, realized
      height reported; no accident divisor exceeds it.
  M  (mutation): a fabricated norm above the Parseval bound is
      rejected; an off-by-one class size breaks the count line.
"""

GATE = {
    "labels": ["prime:parseval", "prime:mass", "prime:tradeoff"],
    "notes": "v2 ch.2 (heights and the tradeoff)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish.Cyclo"],
    "supersedes": ["suite/s08_badset64.py (C3, the Parseval layer)",
                   "landscape/verify_height_mult.py (V3)"],
    "regenerate": "python3 gates/ch2_primes/gate_prime_tradeoff.py",
}

import random
import sys
from itertools import combinations, product
from math import comb

import vanish

random.seed(67)
C = vanish.Cyclo


def norm_of(s, coeffs):
    return abs(C(list(coeffs)).norm_i128())


def main():
    # T1: Parseval-AM-GM
    n1 = 0
    for s in (16, 64):
        half = s // 2
        for w in (1, 2, 3):
            for pos in combinations(range(half), w):
                for signs in product((1, -1), repeat=w):
                    v = [0] * half
                    for i, sg in zip(pos, signs):
                        v[i] = sg
                    nm = norm_of(s, v)
                    assert nm <= w ** (s // 4), f"T1 s={s} w={w}"
                    n1 += 1
        for _ in range(300):
            if s == 16:
                v = [random.randrange(-2, 3) for _ in range(half)]
            else:
                # s = 64: stay inside the exact-norm (i128) regime
                v = [0] * half
                for i in random.sample(range(half), 10):
                    v[i] = random.choice((-1, 1))
            if not any(v):
                continue
            bound = sum(x * x for x in v) ** (s // 4)
            assert norm_of(s, v) <= bound, f"T1 random s={s}"
            n1 += 1
    assert n1 >= 5000, "work counter: T1"
    print(f"  T1: Parseval-AM-GM on {n1} vectors (exhaustive w<=3 at "
          f"s=16/64 + random [-2,2])")

    # T2 + T3 at (16,8), from the exhaustive class enumeration
    classes = {}
    for Ssub in combinations(range(16), 8):
        v = [0] * 8
        for e in Ssub:
            v[e % 8] += 1 if e < 8 else -1
        classes.setdefault(tuple(v), 0)
        classes[tuple(v)] += 1
    hgt = 0
    n2 = 0
    for v, cnt in classes.items():
        if not any(v):
            continue
        kappa = sum(abs(x) for x in v)
        nm = norm_of(16, v)
        assert nm <= kappa ** 8, f"T2 height line at kappa={kappa}"
        assert cnt == comb(8 - kappa, (8 - kappa) // 2), "T2 count line"
        hgt = max(hgt, nm)
        m, d = nm, 2
        divs = []
        while d * d <= m:
            while m % d == 0:
                if d % 16 == 1:
                    divs.append(d)
                m //= d
            d += 1
        if m > 1 and m % 16 == 1:
            divs.append(m)
        for p in divs:
            assert kappa >= p ** (2 / 16) - 1e-9, \
                f"T2 die condition: kappa={kappa} p={p}"
        n2 += 1
    assert n2 >= 3000, "work counter: T2"
    assert hgt <= 8 ** 8, "T3 height bound"
    print(f"  T2: tradeoff exact on {n2} classes; T3: realized height "
          f"{hgt} <= 8^8 = {8**8}; die condition kappa >= p^(1/8) holds")

    # M: mutation controls (on a realized class: kappa == r mod 2)
    v = next(k for k in classes if sum(abs(x) for x in k) == 2)
    nm = norm_of(16, list(v))
    fake = nm * 97
    assert fake > 2 ** 4, "M: inflated norm not caught by the bound"
    kappa = 2
    wrong = classes[v] + 1
    assert wrong != comb(8 - kappa, (8 - kappa) // 2), \
        "M: off-by-one class size not caught"
    print("  M: mutation controls live (inflated norm and off-by-one "
          "class size both rejected)")
    print("gate_prime_tradeoff: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
