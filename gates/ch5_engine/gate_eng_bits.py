#!/usr/bin/env python3
r"""Gate: bits are value-determined; the parity relation (streamlined
notes v2, ch. 5 sec 5.4, eng:bits).

Two claims, checked on the unit-equation family's budget pairs (the
richest natural supply of budget-balanced exponent vectors) at
s = 16 and 32:

  (1) the parity relation is the budget read mod 2: for every
      budget-passing target datum q, sum over odd j of q_j is even
      -- equivalently sum_o b_o = 0 over the s/8 fold orbits;
  (2) the bits are value-determined through the congruence class: by
      the cascade's half-bit pattern, the orbit bit b_o (o != o_1)
      can be read off the class of ad(C) in G_s as the odd
      fractional coordinate at the orbit's fold index,
          b_o == [ frac(ad(C))[c(o)] = 1/2 ]   (c(o) odd, != 1),
      and the bit at o_1 is recovered by the relation. Checked for
      every budget pair.

Both checks consume only exact law-table arithmetic; no ring
evaluation, no floats.
"""

GATE = {
    "labels": ["eng:bits", "eng:anatomy"],
    "notes": "v2 ch.5 sec 5.4 (The Collision Theorem -- bits)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["gate_eng_addresslaw.law_table"],
    "supersedes": [],
    "regenerate": "python3 gates/ch5_engine/gate_eng_bits.py",
}

import math
import os
import sys
from fractions import Fraction as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_eng_addresslaw import law_table
from gate_eng_solvability import all_skeletons, budget_signs, target_atoms, \
    exact_address


def fold_index(s, j):
    e = j % s
    if e > s // 2:
        e = s - e
    if e > s // 4:
        e = s // 2 - e
    return e


def run_level(s):
    tab = law_table(s)
    orbits = list(range(1, s // 4, 2))          # orbit reps by fold index
    n_pairs = 0
    for sk in all_skeletons(s):
        p_, h_, sp = sk
        for sg, t2 in budget_signs(s, p_, h_, sp):
            n_pairs += 1
            q = target_atoms(s, p_, h_, sp, t2)
            # bits from the datum
            bits = {}
            for c in orbits:
                tot = 0
                for i, cnt in q.items():
                    if i % 2 == 1 and fold_index(s, i) == c:
                        tot += cnt
                bits[c] = tot % 2
            # (1) parity relation = budget mod 2
            assert sum(bits.values()) % 2 == 0, \
                f"PARITY RELATION s={s} sk={sk} sg={sg}"
            # (2) bits read off the class, via the half-bit pattern
            m = exact_address(s, tab, q)
            for c in orbits:
                if c == 1:
                    continue
                read = int((m[c - 1] % 1) == F(1, 2))
                assert read == bits[c], \
                    f"BIT MISMATCH s={s} sk={sk} orbit c={c}"
            # o_1 via the relation
            b1 = sum(v for c, v in bits.items() if c != 1) % 2
            assert b1 == bits[1], f"O1 RELATION s={s} sk={sk}"
    print(f"  s={s}: {n_pairs} budget pairs; parity relation and "
          f"class-read bits exact on all")


def main():
    for s in (16, 32):
        run_level(s)
    print("gate_eng_bits: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
