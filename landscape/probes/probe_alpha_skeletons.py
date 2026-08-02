"""Probe: the anatomy of alpha — the solvable-skeleton count of the
unit equation (follow-up to stage 66's mass law; the last unknown
in N(s)).

Per skeleton (P, H, sigma) at level L the equation is
prod_H u^x = C_parity, and solvability stratifies as:
  (B) the BUDGET: v((L/4)(1 + prod y)) = v(prod(1 - y_d)) with
      v the pi-adic valuation (v(1-zeta^e) = L/ord(zeta^e)); the
      left side depends on the parity through eps = sign(prod y),
      via T3 = T + (L/2)(1-eps)/2 + L/2 and v = L/ord(zeta^{T3});
      T = 2*sum(P) + sum(H) mod L. T3 = 0 (prod y = -1) is
      degenerate: excluded.
  then torsion + free-part lattice membership (measured here only
  as the residual density within budget-passing classes).

Enumerates ALL skeletons at L in {16, 32}, classifies by
(p, sigma, budget parities), joins the stage-66 solvable set, and
prints density tables: where does the arithmetic thin the
combinatorics, and is the residual density structured?
"""
import sys
from collections import Counter, defaultdict
from itertools import combinations
from math import gcd

sys.path.insert(0, '../..')
import vanish  # noqa: E402

P0 = 2130706433


def exact_solution(L, E):
    lhs = vanish.Cyclo.monomial(L, 0).add(
        vanish.Cyclo.monomial(L, sum(E) % L))
    lhs = vanish.Cyclo([(L // 4) * c for c in lhs.coeffs()])
    return lhs == vanish.Cyclo.prod_one_minus(L, E)


def solutions(L):
    if L <= 16:
        return [list(E) for E in combinations(range(1, L), L // 2)
                if exact_solution(L, list(E))]
    dom = vanish.subgroup(P0, L)
    out = []
    for c in range(L):
        tgt = (L // 4) * (1 + dom[c]) % P0
        out.extend(vanish.valuemap_fiber_members(
            P0, L, list(range(1, L // 2)), list(range(L // 2, L)),
            L // 2, c, 1, tgt, 10**6))
    return out


def skeleton_key(L, E):
    s, half = set(E), L // 2
    pairs, halves = [], []
    for e in range(1, half):
        lo, hi = e in s, (e + half) in s
        if lo and hi:
            pairs.append(e)
        elif lo or hi:
            halves.append(e)
    return (tuple(pairs), tuple(halves), int(half in s))


def v_of(L, e):
    e %= L
    if e == 0:
        return None  # zero element, degenerate
    return L // (L // gcd(e, L))  # = L / ord(zeta^e)


def budget_parities(L, p_, h_, sp):
    """Which parities pi in {0,1} pass the valuation budget."""
    half = L // 2
    # RHS valuation: pairs contribute both elements, halves one
    # (side-independent order), special contributes v(2) = L/2
    vr = 0
    for e in p_:
        vr += v_of(L, e) + v_of(L, e + half)
    for e in h_:
        vr += v_of(L, e)
    if sp:
        vr += half
    # LHS: v(L/4) + v(1 + eps * zeta^T)
    import math
    vl4 = (half) * (int(math.log2(L)) - 2)
    T = (2 * sum(p_) + sum(h_)) % L
    ok = []
    for pi in (0, 1):
        eps = (-1) ** (len(p_) + sp + pi)
        # 1 + eps zeta^T = 1 - zeta^{T3}, T3 = T + half*[eps==1]+...
        t2 = T if eps == -1 else (T + half) % L
        # 1 - zeta^{t2} after absorbing sign: wait for eps=-1:
        # 1 - zeta^T directly; eps=+1: 1 + zeta^T = 1 - zeta^{T+half}
        if t2 % L == 0:
            continue  # prod y = 1 with eps=-1 etc: 1-1=0 degenerate
        vt = v_of(L, t2)
        if vl4 + vt == vr:
            ok.append(pi)
    return tuple(ok)


def all_skeletons(L):
    half = L // 2
    slots = list(range(1, half))
    for sp in (0, 1):
        for p in range(0, half // 2 + 1):
            hsize = half - 2 * p - sp
            if hsize < 0:
                continue
            for P_ in combinations(slots, p):
                rest = [e for e in slots if e not in P_]
                if hsize > len(rest):
                    continue
                for H_ in combinations(rest, hsize):
                    yield (P_, H_, sp)


def main():
    for L in (16, 32):
        sols = solutions(L)
        solvable = set(skeleton_key(L, E) for E in sols)
        tot = Counter()
        sol = Counter()
        vr_excess = defaultdict(Counter)
        for sk in all_skeletons(L):
            p_, h_, sp = sk
            bp = budget_parities(L, p_, h_, sp)
            key = (len(p_), sp, len(bp))
            tot[key] += 1
            if sk in solvable:
                sol[key] += 1
        print(f"===== L = {L}: {len(solvable)} solvable skeletons; "
              f"{sum(tot.values())} total")
        print(f"{'p':>3} {'sp':>3} {'#budget-par':>11} "
              f"{'total':>9} {'solvable':>9} {'density':>9}")
        for key in sorted(tot):
            p, sp, nb = key
            t, s = tot[key], sol[key]
            print(f"{p:>3} {sp:>3} {nb:>11} {t:>9} {s:>9} "
                  f"{s / t if t else 0:>9.4f}")
        # sanity: every solvable skeleton passes budget
        bad = sum(s for (p, sp, nb), s in sol.items() if nb == 0)
        print(f"solvable skeletons failing budget: {bad} "
              f"(must be 0)")


if __name__ == "__main__":
    main()
