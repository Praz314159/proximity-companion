"""Stage 67 — the membership criterion, explicit and exact
(the M-layer of the alpha decomposition; follow-up to stage 66 and
the probes probe_membership / probe_coset_law).

THE CRITERION (all layers now explicit): a budget-passing skeleton
(P, H, sigma) is solvable at parity pi iff
  (M1) the LINEAR CONGRUENCE holds: the target's lattice address
       m(C_pi) = sum_j n_j alpha_j is INTEGRAL, where n = the
       target's atom exponent vector and alpha_j = the exactly
       rational (denominator | 4) address of the unitized atom
       A_j = (1-zeta^j)/(1-zeta)^{v_j}; the alpha table stratifies
       by order class (integral through ord 8; halves entering at
       ord 16; quarters at ord 32 — conjectured denominator law
       max(1, ord/8));
  (M2) the integral address lies in the box B(H); and
  (M3) some realization of the address (<= 2^(a+1) side vectors,
       by the stage-66 mass structure) passes the exact
       Z[zeta_L] check with the right parity.

Audited: the exact-rational pipeline reproduces the complete
solvable sets at L = 16 (55) and L = 32 (9,156) with zero false
positives or misses. (Imports the probe modules; float use is
confined to the one-time alpha-table snap, machine-exact at
1e-14 and certifiable via A_j^4 membership.)
"""
import sys

sys.path.insert(0, 'probes')
sys.path.insert(0, '..')


def main():
    from probes.probe_coset_law import alpha_table  # noqa: E501
    import probes.probe_membership as pm
    from fractions import Fraction

    fails = 0
    for L, n_expect in ((16, 55), (32, 9156)):
        alphas, err = alpha_table(L)
        ok_snap = err < 1e-12
        sols = pm.solutions(L)
        measured = set(pm.skeleton_key(L, E) for E in sols)
        predicted = set()
        for sk in pm.all_skeletons(L):
            p_, h_, sp = sk
            bps = pm.budget_parities(L, p_, h_, sp)
            if not bps:
                continue
            rng = pm.box_ranges(L, h_)
            for pi, eps, t2 in bps:
                n = pm.target_atoms(L, p_, h_, sp, t2)
                k = len(next(iter(alphas.values())))
                m = [Fraction(0)] * k
                for j, c in n.items():
                    if c:
                        m = [x + c * y
                             for x, y in zip(m, alphas[j % L])]
                if any(x.denominator != 1 for x in m):
                    continue
                mi = tuple(int(x) for x in m)
                if not all(rng[c][0] <= mi[c - 1] <= rng[c][1]
                           for c in rng):
                    continue
                hit = False
                for E in pm.realizations(L, p_, h_, sp, mi, pi):
                    if pm.exact_solution(L, E):
                        hit = True
                        break
                if hit:
                    predicted.add(sk)
                    break
        ok = ok_snap and predicted == measured \
            and len(measured) == n_expect
        print(f"[{'PASS' if ok else 'FAIL'}] L={L}: alpha table "
              f"exact-rational (snap {err:.1e}); criterion "
              f"reproduces {len(measured)} solvable skeletons "
              f"(predicted {len(predicted)})")
        fails += not ok
    print("ALL PASS" if not fails else f"{fails} FAILURES")
    return fails


if __name__ == "__main__":
    sys.exit(main())
