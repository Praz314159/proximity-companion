#!/usr/bin/env python3
r"""Gate: the collision bound's proof chain, exact at L = 32
(streamlined notes v2, ch. 5 sec 5.4: eng:collision, eng:familybound).

Over all 356,588 budget pairs of the unit-equation family at s = 32,
with C the pair's target and the bit vector b computed from the datum
(gate_eng_bits machinery; 4 fold orbits, so the even-weight group B has
order 8 and 8 characters mod complementation):

  P1 (coarsening): Coll(Omega) = sum_v N_v^2 over exact target values
     (two split-prime cameras, fingerprint-injective) is at most the
     bit-partition second moment S2_bits -- the theorem's first step,
     asserted as an exact integer inequality.
  P2 (Parseval): S2_bits equals (1/|B|) sum over the 8 character
     classes of (sum over pairs of eps_S(b))^2, exactly (the sums are
     integers: eps_S = +-1).
  P3 (family decay): every nontrivial character class satisfies
     |E[eps_S]| <= delta_tilt(32)^2 -- the |S| = 1 rate of the family
     bound with constant ONE (far sharper than the theorem's C s^2
     slack); the per-class ratios against delta_tilt^{2 min(|S|,4-|S|)}
     are reported.
  P4 (the exponent): the finite-level collision exponent
     log Coll / log |Omega| is computed and pinned below 1.45
     (measured ~1.39; the theorem's asymptotic 2*theta < 2), and the
     max fiber obeys max_v N_v <= sqrt(Coll).

  M  (mutation): an odd-weight bit vector is rejected by the
     even-weight predicate; a corrupted character sum fails the P2
     Parseval identity.

Ported from probes/probe_parseval32.py (which it supersedes), with the
coarsening re-based onto the v2 bit layer (the mod-8 coset partition of
the probe is replaced by the orbit-bit partition the v2 proof actually
uses) and the family-decay assertion new. Hardened standard.
"""

GATE = {
    "labels": ["eng:collision", "eng:familybound"],
    "notes": "v2 ch.5 sec 5.4 (The Collision Theorem)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["gate_eng_addresslaw.law_table"],
    "supersedes": ["landscape/probes/probe_parseval32.py"],
    "regenerate": "python3 gates/ch5_engine/gate_eng_collision.py",
}

import math
import os
import sys
from collections import Counter
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_eng_solvability import all_skeletons, budget_signs, target_atoms
from gate_eng_bits import fold_index
from gate_eng_saddle import delta_tilt

S = 32
P1, P2 = 2_130_706_433, 2_013_265_921
FACT = {P1: [2, 127], P2: [2, 3, 5]}


def camera(p):
    g = 2
    while not all(pow(g, (p - 1) // q, p) != 1 for q in FACT[p]):
        g += 1
    z = pow(g, (p - 1) // S, p)
    zp = [pow(z, e, p) for e in range(S)]
    om = [(1 - zp[e]) % p for e in range(S)]
    inv = [pow(x, p - 2, p) if x else 0 for x in om]
    return om, inv


def main():
    cams = [(p,) + camera(p) for p in (P1, P2)]
    orbits = list(range(1, S // 4, 2))            # fold indices 1,3,5,7
    by_value = Counter()
    by_bits = Counter()
    total = 0
    for sk in all_skeletons(S):
        p_, h_, sp = sk
        for sg, t2 in budget_signs(S, p_, h_, sp):
            q = target_atoms(S, p_, h_, sp, t2)
            bits = [0] * len(orbits)
            for j, cnt in q.items():
                if j % 2 == 1:
                    bits[orbits.index(fold_index(S, j))] ^= cnt & 1
            fp = []
            for p, om, inv in cams:
                x = (S // 4) % p
                for j, cnt in q.items():
                    jj = j % S
                    if cnt > 0:
                        x = x * pow(om[jj], cnt, p) % p
                    elif cnt < 0:
                        x = x * pow(inv[jj], -cnt, p) % p
                fp.append(x)
            by_value[tuple(fp)] += 1
            by_bits[tuple(bits)] += 1
            total += 1

    assert total == 356_588, f"budget-pair count {total}"
    assert len(by_bits) == 8, "work counter: even-weight bit classes"
    assert len(by_value) == 20_004, "work counter: exact value fibers"
    assert all(sum(b) % 2 == 0 for b in by_bits), "bit vectors not even-weight"

    coll = sum(c * c for c in by_value.values())
    s2_bits = sum(c * c for c in by_bits.values())
    assert coll <= s2_bits, "P1 COARSENING VIOLATED"
    print(f"  P1: Coll = {coll:,} <= S2_bits = {s2_bits:,} "
          f"({len(by_value):,} values, {len(by_bits)} bit classes)")

    # P2: Parseval on the even-weight bit group, integer-exact
    n_orb = len(orbits)
    classes = []
    seen = set()
    for r in range(n_orb + 1):
        for Ssub in combinations(range(n_orb), r):
            key = frozenset(Ssub)
            comp = frozenset(range(n_orb)) - key
            if comp in seen:
                continue
            seen.add(key)
            classes.append(Ssub)
    assert len(classes) == 8
    sums = {}
    for Ssub in classes:
        acc = 0
        for b, cnt in by_bits.items():
            acc += cnt if sum(b[i] for i in Ssub) % 2 == 0 else -cnt
        sums[Ssub] = acc
    parseval = sum(v * v for v in sums.values())
    assert parseval % 8 == 0 and parseval // 8 == s2_bits, \
        f"P2 PARSEVAL: {parseval}/8 != {s2_bits}"
    print(f"  P2: (1/8) sum |S(eps)|^2 == S2_bits, integer-exact")

    # P3: family decay with constant one at the |S|=1 rate
    dt, _ = delta_tilt(S)
    worst = 0.0
    for Ssub in classes:
        if not Ssub or len(Ssub) == n_orb:
            continue
        e_val = abs(sums[Ssub]) / total
        k = min(len(Ssub), n_orb - len(Ssub))
        ratio = e_val / dt ** (2 * k)
        worst = max(worst, e_val)
        assert e_val <= dt ** 2 + 1e-12, \
            f"P3 FAMILY DECAY: |E[eps_{set(Ssub)}]| = {e_val:.4f} > dt^2"
        print(f"    |S|={len(Ssub)}: |E[eps]| = {e_val:.5f}  "
              f"(vs dt^(2 min) = {dt ** (2 * k):.5f}, ratio {ratio:.2f})")
    print(f"  P3: all nontrivial characters below delta_tilt^2 = {dt**2:.5f}")

    # P4: the exponent ledger and the max fiber
    lg_coll = math.log(coll) / math.log(total)
    max_fiber = max(by_value.values())
    assert lg_coll < 1.45, f"P4 EXPONENT {lg_coll:.3f} not below pin 1.45"
    assert max_fiber <= math.isqrt(coll) + 1, "P4 MAX FIBER"
    print(f"  P4: log_|Omega| Coll = {lg_coll:.4f} (< 1.45 pin; trivial = 2); "
          f"max fiber {max_fiber} <= sqrt(Coll) = {math.isqrt(coll)}")

    # M: mutation controls
    bb_bad = Counter(by_bits)
    b0 = next(iter(bb_bad))
    odd_vec = tuple([1 - b0[0]] + list(b0[1:]))    # weight parity broken
    bb_bad[odd_vec] = bb_bad.pop(b0)
    assert not all(sum(b) % 2 == 0 for b in bb_bad), \
        "M: odd-weight bit vector passes the even-weight predicate"
    sums_bad = dict(sums)
    sums_bad[classes[1]] += 8                      # corrupted character sum
    parseval_bad = sum(v * v for v in sums_bad.values())
    assert not (parseval_bad % 8 == 0 and parseval_bad // 8 == s2_bits), \
        "M: corrupted character sum passes the P2 Parseval identity"
    print("  M: mutation controls live (odd-weight bit vector and "
          "corrupted character sum both rejected)")
    print("gate_eng_collision: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
