#!/usr/bin/env python3
r"""Gate: the solvability theorem (streamlined notes v2, ch. 5 sec 5.2,
eng:solvability), in the v2 form, against ground truth.

The v2 theorem decides solvability of a skeleton at a sign by three
exact-arithmetic gates: (i) the budget nu(C) = 0; (ii) ad(C) integral
and in Box(H); (iii) a sign-class realizer exists and its torsion
discrepancy theta (eng:argument) satisfies theta == 0 mod s/2 when the
class has an aligned free pair and theta == 0 mod s otherwise. Gate
(iii) replaced the source note's M3, which verified the equation by
direct ring evaluation; the mod-s/2 aligned rule was introduced at the
v2 port (the aligned double flip multiplies the side product by
u_c * u_{s/2-c} = -1).

This gate is therefore a theory checkpoint, not only a code check: it
runs the v2 three-gate stack -- with NO ring evaluation anywhere in the
decision path -- over every budget-passing (skeleton, sign) of the
unit-equation family and asserts, PER SIGN, exact agreement with the
measured ground truth (brute force at L = 16; the MITM fiber census at
L = 32, re-verified in Z[zeta]). Pins: 55 solvable skeletons at L = 16,
9,156 at L = 32; addresses come exactly from the address law
(gate_eng_addresslaw.law_table), no floating point in the decision.

M (mutation): on a truly solvable pair at L = 16 -- a half-integral
address is screened by gate (ii); an address corrupted at an
unsupported coordinate is rejected by gate (iii); an unbalanced
correction vector is rejected by the argument functional's parity
screen. Hardened standard (work counters pin the budget-pair, truth,
and skeleton populations).

Ported from landscape stage 67 (verify_membership_criterion.py) and the
probes it imported (probe_membership, probe_coset_law), all of which it
supersedes; the float log-embedding address machine is replaced by the
exact law table, and M3's ring check moves from the decision path to
the ground-truth side.
"""

GATE = {
    "labels": ["eng:solvability", "eng:standard", "eng:budget",
               "eng:linear", "eng:argument", "eng:box"],
    "notes": "v2 ch.5 sec 5.2 (The Solver -- solvability)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish.Cyclo", "vanish.valuemap_fiber_members",
                    "gate_eng_addresslaw.law_table"],
    "supersedes": ["landscape/verify_membership_criterion.py (stage 67)",
                   "landscape/probes/probe_membership.py",
                   "landscape/probes/probe_coset_law.py"],
    "regenerate": "python3 gates/ch5_engine/gate_eng_solvability.py",
}

import math
import os
import sys
from collections import Counter
from fractions import Fraction
from itertools import combinations, product

import vanish

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_eng_addresslaw import law_table

P0 = 2130706433


# ---------------- ground truth (ring side; never in the decision) ----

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
    assert all(exact_solution(L, E) for E in out), "ground truth not exact"
    return out


def skeleton_and_sign(L, E):
    s, half = set(E), L // 2
    pairs, halves, xsum = [], [], 0
    for e in range(1, half):
        lo, hi = e in s, (e + half) in s
        if lo and hi:
            pairs.append(e)
        elif lo or hi:
            halves.append(e)
            xsum += int(hi)
    return (tuple(pairs), tuple(halves), int(half in s)), xsum % 2


# ---------------- the v2 three-gate stack (exact arithmetic only) ----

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


def v_of(L, e):
    e %= L
    return None if e == 0 else math.gcd(e, L)


def budget_signs(L, p_, h_, sp):
    """Gate (i): signs at which the target is nonzero and nu(C) = 0.
    Returns [(sign, t2)] with C = prod atoms including atom t2."""
    half = L // 2
    vr = sum(v_of(L, e) + v_of(L, e + half) for e in p_) \
        + sum(v_of(L, e) for e in h_) + (half if sp else 0)
    vl4 = half * (int(math.log2(L)) - 2)
    T = (2 * sum(p_) + sum(h_)) % L
    out = []
    for sg in (0, 1):                      # sign eta = (-1)^sg
        eps = (-1) ** (len(p_) + sp + sg)
        t2 = T if eps == -1 else (T + half) % L
        if t2 % L == 0:
            continue                       # zero target: unsolvable
        if vl4 + v_of(L, t2) == vr:
            out.append((sg, t2))
    return out


def target_atoms(L, p_, h_, sp, t2):
    n = Counter()
    n[L // 2] += int(math.log2(L)) - 2
    n[t2] += 1
    if sp:
        n[L // 2] -= 1
    for e in p_:
        n[(2 * e) % L] -= 1
    for e in h_:
        n[e] -= 1
    return n


def exact_address(L, tab, atom_exps):
    k = L // 4 - 1
    m = [Fraction(0)] * k
    for j, c in atom_exps.items():
        if c:
            m = [x + c * y for x, y in zip(m, tab[j % L])]
    return m


def theta_of(L, q_side, q_target):
    """eng:argument: the discrepancy theta with 2*theta == sum j*Delta_j
    - (L/2) sum Delta_j (mod 2L); asserts the RHS is even."""
    d = Counter(q_side)
    d.subtract(q_target)
    rhs = (sum(j * c for j, c in d.items())
           - (L // 2) * sum(d.values())) % (2 * L)
    assert rhs % 2 == 0, "argument functional parity violated"
    return (rhs // 2) % L


def gate3(L, p_, h_, sp, m, sg, q_target):
    """Gate (iii), v2 form: a sign-sg realizer exists and its theta
    passes at the aligned-freedom modulus. No ring evaluation."""
    half, quarter = L // 2, L // 4
    hs = set(h_)
    forced = {}
    aligned_free = False
    for c in range(1, quarter):
        inc, incc = c in hs, (half - c) in hs
        mc = m[c - 1]
        if not inc and not incc:
            if mc != 0:
                return False
            continue
        if inc and incc:
            if mc == 1:
                forced[c], forced[half - c] = 1, 0
            elif mc == -1:
                forced[c], forced[half - c] = 0, 1
            elif mc == 0:
                aligned_free = True
                forced[c], forced[half - c] = 0, 0   # one class rep
            else:
                return False
        elif inc:
            if mc not in (0, 1):
                return False
            forced[c] = mc
        else:
            if mc not in (-1, 0):
                return False
            forced[half - c] = -mc
    tors = quarter in hs
    # sign classes: torsion slot free flips the sign; else sign forced
    reps = []
    if tors:
        for xt in (0, 1):
            sides = dict(forced)
            sides[quarter] = xt
            reps.append(sides)
    else:
        reps.append(dict(forced))
    for sides in reps:
        if sum(sides.values()) % 2 != sg:
            continue
        q_side = Counter()
        for e, x in sides.items():
            if x:
                q_side[e + half] += 1
                q_side[e] -= 1
            # x = 0 contributes the reference side: no unit factor
        th = theta_of(L, q_side, q_target)
        mod = half if aligned_free else L
        if th % mod == 0:
            return True
    return False


def run_level(L, n_expect, n_budget_expect, n_pairs_expect):
    tab = law_table(L)
    truth = set()
    for E in solutions(L):
        truth.add(skeleton_and_sign(L, E))
    predicted = set()
    n_budget = 0
    for sk in all_skeletons(L):
        p_, h_, sp = sk
        for sg, t2 in budget_signs(L, p_, h_, sp):
            n_budget += 1
            q = target_atoms(L, p_, h_, sp, t2)
            m = exact_address(L, tab, q)                 # gate (ii)
            if any(x.denominator != 1 for x in m):
                continue
            mi = [int(x) for x in m]
            if gate3(L, p_, h_, sp, mi, sg, q):          # gate (iii)
                predicted.add((sk, sg))
    only_pred = predicted - truth
    only_true = truth - predicted
    assert not only_pred, f"L={L}: v2 gates accept {len(only_pred)} non-solutions"
    assert not only_true, f"L={L}: v2 gates miss {len(only_true)} solutions"
    n_sk = len({sk for sk, _ in truth})
    assert n_sk == n_expect, f"L={L}: {n_sk} solvable skeletons != {n_expect}"
    assert n_budget == n_budget_expect, \
        f"work counter: L={L} budget pairs {n_budget} != {n_budget_expect}"
    assert len(truth) == n_pairs_expect, \
        f"work counter: L={L} truth pairs {len(truth)} != {n_pairs_expect}"
    print(f"  L={L}: {n_budget} budget pairs; v2 three-gate stack == ground "
          f"truth PER SIGN ({len(truth)} solvable (skeleton, sign) pairs, "
          f"{n_sk} skeletons)")


def main():
    for L, n_expect, n_budget_expect, n_pairs_expect in (
            (16, 55, 268, 88), (32, 9156, 356_588, 15_564)):
        run_level(L, n_expect, n_budget_expect, n_pairs_expect)

    # M: mutation controls (L = 16; cheap single objects, no re-run)
    L = 16
    tab = law_table(L)
    found = None
    for sk in all_skeletons(L):
        p_, h_, sp = sk
        for sg, t2 in budget_signs(L, p_, h_, sp):
            q = target_atoms(L, p_, h_, sp, t2)
            m = exact_address(L, tab, q)
            if any(x.denominator != 1 for x in m):
                continue
            mi = [int(x) for x in m]
            if not gate3(L, p_, h_, sp, mi, sg, q):
                continue
            hs = set(h_)
            slot = next((c for c in range(1, L // 4)
                         if c not in hs and (L // 2 - c) not in hs), None)
            if slot is not None:
                found = (p_, h_, sp, sg, q, m, mi, slot)
                break
        if found:
            break
    assert found is not None, "M: no solvable pair with a free slot at L=16"
    p_, h_, sp, sg, q, m, mi, slot = found
    m_bad = list(m)
    m_bad[0] += Fraction(1, 2)                     # half-integral address
    assert any(x.denominator != 1 for x in m_bad), \
        "M: half-integral address passes gate (ii)"
    mi_bad = list(mi)
    mi_bad[slot - 1] += 1                          # unsupported coordinate
    assert not gate3(L, p_, h_, sp, mi_bad, sg, q), \
        "M: corrupted address accepted by gate (iii)"
    try:
        theta_of(L, Counter({1: 1}), Counter())    # unbalanced correction
        parity_caught = False
    except AssertionError:
        parity_caught = True
    assert parity_caught, \
        "M: unbalanced correction passes the argument parity screen"
    print("  M: mutation controls live (half-integral address, corrupted "
          "coordinate, unbalanced correction all rejected)")
    print("gate_eng_solvability: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
