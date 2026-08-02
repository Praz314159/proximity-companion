"""Stage 66 — the mass law of the unit-equation solution census,
proven and audited (follow-up to probes/probe_lattice_box and
probe_mass_anomalies).

THE LAW (proven by parity collapse + canonical form + independence
+ torsion exclusion): fix a skeleton (pairs, halves H, special
flag) at level L. The unit equation reads prod_H u_e^{x_e} = C_pi
with pi the side-sum parity, so per parity class the solutions are
a level set of the unit-product map. Two same-parity solutions
differ exactly by an EVEN number of double-flips of ALIGNED
complementary pairs {c, L/2-c} in H (aligned: x_c = x_{L/2-c});
the torsion slot L/4 and all other bits are frozen within a
class. Hence per-parity solution sets are affine cosets of
F_2^{a_pi - 1} (a_pi = aligned comp pairs; dim 0 if a_pi <= 1),
and

    mass = sum over nonempty parity classes of 2^{max(a_pi-1,0)}:

powers of two when the two alignments agree, 3*2^d when they
differ by one (the observed 6's), general 2^k + 2^k' allowed.

Audited here on the COMPLETE solution sets at levels 8, 16, 32
(8 + 94 + 26,084 solutions): per class, the measured difference
set EQUALS the predicted group exactly (not just in dimension);
alignment is class-constant; frozen bits are frozen; the mass
histogram is reproduced; the |a_0 - a_1| spectrum is reported.
"""
import sys
from collections import defaultdict
from itertools import combinations

sys.path.insert(0, '..')
import vanish  # noqa: E402

P = 2130706433


def exact_solution(L, E):
    lhs = vanish.Cyclo.monomial(L, 0).add(
        vanish.Cyclo.monomial(L, sum(E) % L))
    k = L // 4
    lhs = vanish.Cyclo([k * c for c in lhs.coeffs()])
    return lhs == vanish.Cyclo.prod_one_minus(L, E)


def solutions(L):
    if L <= 16:
        return [list(E) for E in combinations(range(1, L), L // 2)
                if exact_solution(L, list(E))]
    dom = vanish.subgroup(P, L)
    out = []
    for c in range(L):
        tgt = (L // 4) * (1 + dom[c]) % P
        out.extend(vanish.valuemap_fiber_members(
            P, L, list(range(1, L // 2)), list(range(L // 2, L)),
            L // 2, c, 1, tgt, 10**6))
    assert all(exact_solution(L, E) for E in out)
    return out


def skeleton(L, E):
    s, half = set(E), L // 2
    pairs, halves, sides = [], [], {}
    for e in range(1, half):
        lo, hi = e in s, (e + half) in s
        if lo and hi:
            pairs.append(e)
        elif lo or hi:
            halves.append(e)
            sides[e] = int(hi)
    return (tuple(pairs), tuple(halves), int(half in s)), sides


def check_level(L):
    sols = solutions(L)
    groups = defaultdict(list)
    for E in sols:
        key, sides = skeleton(L, E)
        groups[key].append(sides)

    quarter = L // 4
    ok_coset = ok_frozen = ok_mass = True
    gap_spectrum = defaultdict(int)
    mass_hist = defaultdict(int)

    for (p_, h_, sp), members in groups.items():
        comp = [c for c in h_ if c < quarter and (L // 2 - c) in h_]
        by_par = defaultdict(list)
        for sides in members:
            by_par[sum(sides.values()) % 2].append(sides)
        a_by_par = {}
        for par, cls in by_par.items():
            # alignment must be class-constant
            aligns = {tuple(sorted(c for c in comp
                                   if s0[c] == s0[L // 2 - c]))
                      for s0 in cls}
            ok_coset &= len(aligns) == 1
            aligned = next(iter(aligns))
            a = len(aligned)
            a_by_par[par] = a
            # predicted group: even-sized unions of aligned
            # double-flips; check EXACT set equality
            base = cls[0]
            got = {tuple(sorted((e, v) for e, v in s0.items()))
                   for s0 in cls}
            pred = set()
            for r in range(0, a + 1, 2):
                for combo in combinations(aligned, r):
                    s0 = dict(base)
                    for c in combo:
                        s0[c] ^= 1
                        s0[L // 2 - c] ^= 1
                    pred.add(tuple(sorted(s0.items())))
            ok_coset &= got == pred
            # frozen bits: non-aligned/non-comp/torsion constant
            for e in h_:
                if e in aligned or (L // 2 - e) in aligned:
                    continue
                ok_frozen &= len({s0[e] for s0 in cls}) == 1
        # mass formula
        pred_mass = sum(2 ** max(a - 1, 0)
                        for a in a_by_par.values())
        ok_mass &= pred_mass == len(members)
        mass_hist[len(members)] += 1
        if len(a_by_par) == 2:
            gap_spectrum[abs(a_by_par[0] - a_by_par[1])] += 1
    return (len(sols), len(groups), ok_coset, ok_frozen, ok_mass,
            dict(mass_hist), dict(gap_spectrum))


def main():
    fails = 0
    for L, n_expect in ((8, 8), (16, 94), (32, 26084)):
        n, ncfg, okc, okf, okm, hist, gaps = check_level(L)
        ok = (n == n_expect) and okc and okf and okm
        print(f"[{'PASS' if ok else 'FAIL'}] L={L}: {n} solutions, "
              f"{ncfg} skeletons; cosets exact={okc}, frozen={okf}, "
              f"mass formula={okm}")
        print(f"       masses {dict(sorted(hist.items()))}; "
              f"|a0-a1| spectrum {dict(sorted(gaps.items()))}")
        fails += not ok
    print("ALL PASS" if not fails else f"{fails} FAILURES")
    return fails


if __name__ == "__main__":
    sys.exit(main())
