"""Probe: the coset-map law (M1 made explicit). Unitize the atoms:
A_j = (1 - zeta^j)/(1 - zeta)^{v_j} is a unit; every budget-passing
target factors EXACTLY as C = prod A_j^{n_j}, so addresses are
LINEAR: m(C) = sum n_j alpha_j with alpha_j = address(A_j) --
rational constants. The M1 sublattice gate becomes the explicit
congruence sum n_j frac(alpha_j) = 0 (mod 1).

Outputs: (1) the alpha table (denominators and fractional patterns
by 2-adic class of j -- the law); (2) end-to-end revalidation: the
full membership pipeline rerun with exact linear addresses must
reproduce the solvable sets (55 / 9156) exactly.
"""
import math
import sys
from fractions import Fraction
from collections import Counter

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, '../..')
from probe_membership import (AddressMachine, all_skeletons,
                              budget_parities, target_atoms,
                              box_ranges, realizations,
                              exact_solution, solutions,
                              skeleton_key)


def alpha_table(L):
    am = AddressMachine(L)
    alphas, maxerr = {}, 0.0
    for j in range(1, L):
        vj = L // (L // math.gcd(j, L))
        logA = am.atom_logs[j] - vj * am.atom_logs[1]
        m = am.pinv @ logA
        snapped = [Fraction(round(4 * x), 4) for x in m]
        maxerr = max(maxerr, max(abs(float(s) - x)
                                 for s, x in zip(snapped, m)))
        alphas[j] = tuple(snapped)
    return alphas, maxerr


def main():
    for L in (16, 32):
        alphas, err = alpha_table(L)
        print(f"===== L = {L}: alpha table "
              f"(max snap error {err:.2e})")
        pat = Counter()
        for j in sorted(alphas):
            fr = tuple(sorted({float(x - int(x)) % 1
                               for x in alphas[j]
                               if x != int(x)}))
            ordj = L // math.gcd(j, L)
            pat[(ordj, fr)] += 1
        for (ordj, fr), cnt in sorted(pat.items()):
            print(f"  ord {ordj:>2}: frac pattern {fr}  x{cnt}")

        # end-to-end revalidation with exact linear addresses
        sols = solutions(L)
        measured = set(skeleton_key(L, E) for E in sols)
        predicted = set()
        for sk in all_skeletons(L):
            p_, h_, sp = sk
            bps = budget_parities(L, p_, h_, sp)
            if not bps:
                continue
            rng = box_ranges(L, h_)
            for pi, eps, t2 in bps:
                n = target_atoms(L, p_, h_, sp, t2)
                k = len(next(iter(alphas.values())))
                m = [Fraction(0)] * k
                for j, c in n.items():
                    if c:
                        a = alphas[j % L]
                        m = [x + c * y for x, y in zip(m, a)]
                if any(x.denominator != 1 for x in m):
                    continue  # M1: sublattice congruence fails
                mi = tuple(int(x) for x in m)
                if not all(rng[c][0] <= mi[c - 1] <= rng[c][1]
                           for c in rng):
                    continue  # M2: box miss
                for E in realizations(L, p_, h_, sp, mi, pi):
                    if exact_solution(L, E):
                        predicted.add(sk)
                        break
                if sk in predicted:
                    break
        print(f"  exact-linear pipeline: predicted "
              f"{len(predicted)}, measured {len(measured)}, "
              f"MATCH: {predicted == measured}")


if __name__ == "__main__":
    main()
