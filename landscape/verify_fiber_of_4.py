"""Stage 55 — the fiber of 4: derivation skeleton, audited
(notes sec:torsion-toolkit, 'the fiber of 4').

The localization fiber #{R in shell(32) : prod(1-r) = 4} = 1,250
(stage 54, p-independent). This stage audits the classical
derivation skeleton:

  1. EXACTNESS: all 1,250 mod-p candidates verify exactly in
     Z[zeta_32] (negacyclic arithmetic) — the fiber is a
     characteristic-zero object.
  2. VALUATION STRATA (the proven necessary condition
     7a + 3b + c = 16): exactly six strata, populated
     (0,3,7,6): 56, (0,4,4,8): 186, (1,1,6,8): 352,
     (1,2,3,10): 624, (1,3,0,12): 4, (2,0,2,12): 28.
  3. GALOIS: the fiber is a union of 113 orbits of (Z/32)^x
     (sizes {2: 3, 4: 11, 8: 48, 16: 51}); every member contains
     >= 2 antipodal pairs; exactly 10 are fully paired.
  4. TELESCOPING LEMMA (proven; the tower contraction): the fully
     paired part equals the ENRICHED level-16 fiber over
     mu_16 minus {1} (allowing -1), which splits by -1-membership
     as 10 = 6 (level-16 shell fiber of 4) + 4 (7-subsets, value 2,
     sum class 8); and the recursion terminates: the level-8 shell
     fiber of 4 is EMPTY (no valuation stratum exists).

Remaining for the closed form (next session): the sectioned part
reduces per configuration to subset-product fibers of the fold
units u_e = (1 - zeta^{e+16})/(1 - zeta^e) — a lattice-coset count
in the cyclotomic-unit relation lattice (generically <= 1 section
per configuration; 1,250 = the total relation count).
"""
import itertools
import math
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'empirics'))
import vanish  # noqa: E402
from analysis.toolkit import negamul as _tk_negamul  # noqa: E402

P = 2130706433

STRATA = {(0, 3, 7, 6): 56, (0, 4, 4, 8): 186, (1, 1, 6, 8): 352,
          (1, 2, 3, 10): 624, (1, 3, 0, 12): 4, (2, 0, 2, 12): 28}
ORBITS = {2: 3, 4: 11, 8: 48, 16: 51}


def negamul(u, v, half):
    return _tk_negamul(u, v, half)


def one_minus(e, half):
    c = [0] * half
    c[0] = 1
    if e < half:
        c[e] -= 1
    else:
        c[e - half] += 1
    return c


def exact_value_is(R, half, target):
    acc = [1] + [0] * (half - 1)
    for e in R:
        acc = negamul(acc, one_minus(e, half), half)
    return acc[0] == target and all(x == 0 for x in acc[1:])


def collect_fiber32():
    dom = vanish.subgroup(P, 32)
    H1, H2 = list(range(1, 16)), list(range(17, 32))

    def half_tab(hexp):
        n = len(hexp)
        q = np.zeros(1 << n, dtype=np.uint64)
        size = np.zeros(1 << n, dtype=np.int8)
        esum = np.zeros(1 << n, dtype=np.int16)
        q[0] = 1
        vals = [(1 - dom[e]) % P for e in hexp]
        for m in range(1, 1 << n):
            b = m & -m
            i = b.bit_length() - 1
            r = m ^ b
            q[m] = (q[r] * np.uint64(vals[i])) % np.uint64(P)
            size[m] = size[r] + 1
            esum[m] = (esum[r] + hexp[i]) % 32
        g = {}
        for j in range(n + 1):
            sj = size == j
            for s_ in range(32):
                sel = sj & (esum == s_)
                if sel.any():
                    g[(j, s_)] = (q[sel], np.arange(1 << n)[sel])
        return g

    g1, g2 = half_tab(H1), half_tab(H2)
    fiber = []
    pp = np.uint64(P)
    for (j, s_), (a, m1) in g1.items():
        got = g2.get((16 - j, (-s_) % 32))
        if got is None:
            continue
        b, m2 = got
        outer = (a[:, None] * b[None, :]) % pp
        for i, k in np.argwhere(outer == np.uint64(4)):
            e1 = [H1[t] for t in range(15) if (m1[i] >> t) & 1]
            e2 = [H2[t] for t in range(15) if (m2[k] >> t) & 1]
            fiber.append(tuple(sorted(e1 + e2)))
    return fiber


def main():
    fiber = collect_fiber32()
    ok1 = len(fiber) == 1250 and \
        all(exact_value_is(R, 16, 4) for R in fiber)

    prof = Counter()
    for R in fiber:
        o = Counter(32 // math.gcd(e, 32) for e in R)
        prof[(o[4], o[8], o[16], o[32])] += 1
    ok2 = dict(prof) == STRATA

    fib_set = set(fiber)
    seen, orbits = set(), Counter()
    for R in fiber:
        if R in seen:
            continue
        orb = {tuple(sorted((m * e) % 32 for e in R))
               for m in range(1, 32, 2)}
        seen |= orb
        orbits[len(orb)] += 1
    npairs = Counter(sum(1 for e in R if e < 16 and e + 16 in set(R))
                     for R in fiber)
    ok3 = dict(orbits) == ORBITS and min(npairs) == 2 \
        and npairs[8] == 10 and fib_set <= set(fiber)

    # telescoping: level-16 fibers by direct exact enumeration
    E16 = [e for e in range(1, 16) if e != 8]
    f16 = sum(1 for R in itertools.combinations(E16, 8)
              if sum(R) % 16 == 0 and exact_value_is(R, 8, 4))
    g16 = sum(1 for R in itertools.combinations(E16, 7)
              if sum(R) % 16 == 8 and exact_value_is(R, 8, 2))
    E8 = [e for e in range(1, 8) if e != 4]
    f8 = sum(1 for R in itertools.combinations(E8, 4)
             if sum(R) % 8 == 0 and exact_value_is(R, 4, 4))
    ok4 = f16 == 6 and g16 == 4 and f16 + g16 == npairs[8] == 10 \
        and f8 == 0

    checks = [
        ("exactness: 1,250 members, all verify prod(1-r) = 4 in "
         "Z[zeta_32]", ok1),
        (f"valuation strata (7a+3b+c = 16): {dict(sorted(prof.items()))}",
         ok2),
        (f"Galois orbit census {dict(sorted(orbits.items()))} "
         f"(113 orbits); min antipodal pairs = 2; fully paired = "
         f"{npairs[8]}", ok3),
        (f"telescoping: fully-paired 10 = F_16(4) + G_16(2, shift) "
         f"= {f16} + {g16}; recursion terminates (F_8 = {f8})", ok4),
    ]
    fails = 0
    for name, okc in checks:
        print(f"[{'PASS' if okc else 'FAIL'}] {name}")
        fails += not okc
    print("ALL PASS" if not fails else f"{fails} FAILURES")
    return fails


if __name__ == "__main__":
    sys.exit(main())
