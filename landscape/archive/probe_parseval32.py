"""Probe: the Parseval/contraction check at L = 32 (the pivot test).

The contraction claim: the census's second moment is one spectral
statement -- fibers of the value map are fibers of the invariant
coordinates (valuation, exact address, torsion), and the collision
count decomposes by Parseval into a main term plus the resonant
family, with everything else null-scale.

Over all 356,588 budget pairs at L = 32, with C = the pair's target
unit:
  (1) exact value partition: fingerprint C at two split primes
      (injective on values w.h.p.); S2_value = sum N_v^2;
  (2) exact-address partition: m4 = 4*sum n_j alpha_j (integer at
      L = 32); S2_addr = sum over m4-classes of count^2
      (coarser than value only by torsion);
  (3) mod-8 coset partition (the M1 truncation): S2_coset, and its
      Parseval identity S2_coset = (1/|H|) sum_psi |S(psi)|^2
      verified against the 16-character spectrum;
  (4) the decomposition: main term total^2/|H|, + the fold-pair
      family's |S|^2, + the rest -- the G1-shaped statement in
      miniature, exact.
"""
import math
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, '../..')
from probe_m1_group import alpha_law
from probe_m1_spectrum import a8_rows, h_group, dual_reps
from probe_membership import (all_skeletons, budget_parities,
                              target_atoms)

L = 32
k = L // 4 - 1
P1, P2 = 2_130_706_433, 2_013_265_921


def camera(p):
    """z of order L mod p, plus (1 - z^e) and inverse tables."""
    from probe_m1_group import group_order  # noqa: F401 (import path)
    # find generator via vanish-independent arithmetic
    def powmod(b, e):
        return pow(b, e, p)
    g = 2
    fact = {2_130_706_433: [2, 127], 2_013_265_921: [2, 3, 5]}[p]
    while not all(powmod(g, (p - 1) // q) != 1 for q in fact):
        g += 1
    z = powmod(g, (p - 1) // L)
    zp = [1] * L
    for e in range(1, L):
        zp[e] = zp[e - 1] * z % p
    om = [(1 - zp[e]) % p for e in range(L)]
    inv = [pow(x, p - 2, p) if x else 0 for x in om]
    return zp, om, inv


def main():
    al = alpha_law(L)
    a4 = {j: [int(4 * x) for x in al[j]] for j in range(1, L)}
    cams = [(P1,) + camera(P1), (P2,) + camera(P2)]

    by_value = Counter()
    by_addr = Counter()
    by_coset = Counter()
    total = 0
    for sk in all_skeletons(L):
        p_, h_, sp = sk
        for pi, eps, t2 in budget_parities(L, *sk):
            n = target_atoms(L, *sk, t2)
            m4 = [0] * k
            for j, cnt in n.items():
                if cnt:
                    row = a4[j % L]
                    for c in range(k):
                        m4[c] += cnt * row[c]
            fp = []
            for p, zp, om, inv in cams:
                x = (L // 4) % p
                for j, cnt in n.items():
                    jj = j % L
                    if cnt > 0:
                        x = x * pow(om[jj], cnt, p) % p
                    elif cnt < 0:
                        x = x * pow(inv[jj], -cnt, p) % p
                fp.append(x)
            # n includes the target atom t2 with +1 and (L/4) factor
            # -- C = (L/4) * prod atoms^{n_j}; fingerprint = C mod p
            by_value[tuple(fp)] += 1
            by_addr[tuple(m4)] += 1
            by_coset[tuple((2 * x) % 8 for x in m4)] += 1
            total += 1

    s2v = sum(c * c for c in by_value.values())
    s2a = sum(c * c for c in by_addr.values())
    s2c = sum(c * c for c in by_coset.values())
    print(f"pairs {total}")
    print(f"value classes {len(by_value)}, S2_value = {s2v:,}")
    print(f"addr  classes {len(by_addr)},  S2_addr  = {s2a:,}")
    print(f"coset classes {len(by_coset)},   S2_coset = {s2c:,}")

    # Parseval on the coset partition
    rows = a8_rows(L, 8)
    H, gens = h_group(L, 8, rows)
    reps = dual_reps(H, gens, 8, k, np.random.default_rng(7))
    import cmath
    ssq = 0.0
    fam_ssq = 0.0
    triv_ssq = 0.0
    spec = []
    for hp in reps:
        s = sum(cnt * cmath.exp(2j * cmath.pi
                                * sum(a * b for a, b in zip(hp, g)) / 8)
                for g, cnt in by_coset.items())
        m2 = abs(s) ** 2
        ssq += m2
        spec.append(m2)
        if all(v % 8 == 0 for v in
               (sum(a * b for a, b in zip(hp, g)) for g in gens)):
            triv_ssq += m2
    spec.sort(reverse=True)
    parseval = ssq / len(H)
    print(f"\nParseval: (1/|H|) sum |S|^2 = {parseval:,.1f} "
          f"vs S2_coset {s2c:,}  match: "
          f"{abs(parseval - s2c) < 1}")
    main_term = total * total / len(H)
    # family = next-largest |S|^2 after trivial (quadruplet at 32)
    fam = sum(spec[1:5]) / len(H)
    rest = parseval - main_term - fam
    print(f"decomposition of S2_coset:")
    print(f"  main term  total^2/|H|      = {main_term:,.0f} "
          f"({main_term / s2c:.3f})")
    print(f"  fold-pair family (4 chars)  = {fam:,.0f} "
          f"({fam / s2c:.3f})")
    print(f"  rest (11 characters)        = {rest:,.0f} "
          f"({rest / s2c:.3f})")
    print(f"\nrefinement ratios: S2_addr/S2_coset = {s2a / s2c:.4f}, "
          f"S2_value/S2_addr = {s2v / s2a:.4f}")


if __name__ == "__main__":
    main()
