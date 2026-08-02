#!/usr/bin/env python3
r"""Gate: the mass law (streamlined notes v2, ch. 5 sec 5.2, eng:mass).

Within a sign class, solutions of a standard equation differ exactly by
even-sized unions of aligned double flips, so per-sign solution sets are
affine cosets of F_2^{max(a-1,0)} and the mass is the sum of the class
sizes over solvable signs (eng:mass). This gate audits the law on the
COMPLETE solution sets of the unit-equation family (the first family,
eng:family) at levels 8, 16, 32 -- 8 + 94 + 26,084 solutions: per class
the measured difference set EQUALS the predicted group exactly (set
equality, not dimension), alignment is class-constant, frozen bits are
frozen, and the mass histogram is reproduced.

M (mutation): a single half-flip of a real member and an ODD union of
aligned double flips are both rejected by the ground-truth ring
predicate (exact_solution) -- exactly the corruptions the mass law's
even-union group must exclude.

Ported from landscape stage 66 (verify_mass_law.py), which it
supersedes, together with the probes it formalized
(probe_lattice_box, probe_mass_anomalies). Hardened standard.
"""

GATE = {
    "labels": ["eng:mass"],
    "notes": "v2 ch.5 sec 5.2 (The Solver -- the mass law)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish.Cyclo", "vanish.valuemap_fiber_members"],
    "supersedes": ["landscape/verify_mass_law.py (stage 66)",
                   "landscape/probes/probe_lattice_box.py",
                   "landscape/probes/probe_mass_anomalies.py"],
    "regenerate": "python3 gates/ch5_engine/gate_eng_mass.py",
}

import sys
from collections import defaultdict
from itertools import combinations

import vanish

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
    for L, n_expect, ncfg_expect in ((8, 8, 6), (16, 94, 55),
                                     (32, 26084, 9156)):
        n, ncfg, okc, okf, okm, hist, gaps = check_level(L)
        ok = (n == n_expect) and okc and okf and okm
        assert ncfg == ncfg_expect, \
            f"work counter: L={L} skeletons {ncfg} != {ncfg_expect}"
        assert sum(k * v for k, v in hist.items()) == n_expect, \
            f"work counter: L={L} mass histogram total"
        print(f"[{'PASS' if ok else 'FAIL'}] L={L}: {n} solutions, "
              f"{ncfg} skeletons; cosets exact={okc}, frozen={okf}, "
              f"mass formula={okm}")
        print(f"       masses {dict(sorted(hist.items()))}; "
              f"|a0-a1| spectrum {dict(sorted(gaps.items()))}")
        fails += not ok

    # M: mutation controls (L = 16; the ground-truth ring predicate
    # must reject exactly the moves outside the even-union group)
    L = 16
    groups = defaultdict(list)
    for E in solutions(L):
        key, sides = skeleton(L, E)
        groups[key].append(sides)
    assert len(groups) == 55, "work counter: M groups"

    def rebuild(p_, sp, sides):
        E = []
        for e in p_:
            E += [e, e + L // 2]
        for e, x in sides.items():
            E.append(e + (L // 2) * x)
        if sp:
            E.append(L // 2)
        return E

    # 1) single half-flip of a real member leaves the solution set
    (p_, h_, sp), members = next((k, m) for k, m in groups.items()
                                 if len(m) >= 2)
    sides = dict(members[0])
    assert exact_solution(L, rebuild(p_, sp, sides)), "M sanity: member solves"
    e0 = next(iter(sides))
    sides_bad = dict(sides)
    sides_bad[e0] ^= 1
    assert not exact_solution(L, rebuild(p_, sp, sides_bad)), \
        "M: single half-flip still solves (mass law would overcount)"

    # 2) an ODD union of aligned double flips leaves the solution set:
    #    the diff of two same-parity members is an even union of >= 2
    #    aligned pairs; flipping exactly one of those pairs is odd
    found = None
    for (p2, h2, sp2), mem2 in groups.items():
        by_par = defaultdict(list)
        for s0 in mem2:
            by_par[sum(s0.values()) % 2].append(s0)
        for cls in by_par.values():
            if len(cls) >= 2:
                diff = [e for e in cls[0] if cls[0][e] != cls[1][e]]
                if len(diff) >= 4:
                    found = (p2, sp2, cls, diff)
                    break
        if found:
            break
    assert found is not None, "work counter: M coset class of rank >= 1"
    p2, sp2, cls, diff = found
    c0 = next(c for c in diff if (L // 2 - c) in diff and c < L // 2 - c)
    s_odd = dict(cls[0])
    s_odd[c0] ^= 1
    s_odd[L // 2 - c0] ^= 1                   # one aligned pair: odd union
    assert not exact_solution(L, rebuild(p2, sp2, s_odd)), \
        "M: odd union of aligned double flips still solves"
    print("  M: mutation controls live (single half-flip and odd aligned "
          "union both rejected by the ring predicate)")

    print("gate_eng_mass: ALL PASS" if not fails else f"gate_eng_mass: {fails} FAILURES")
    return fails


if __name__ == "__main__":
    sys.exit(main())
