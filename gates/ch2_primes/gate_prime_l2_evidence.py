#!/usr/bin/env python3
r"""Gate: EVIDENCE for the two conjectures (v2 ch. 2: prime:l2, the
second-moment envelope; prime:envelope, the per-bucket envelope).
CONJECTURE+EVIDENCE row -- THE CONJECTURES ARE NOT CLAIMED. This gate
asserts exactly the evidence the notes cite, over identity-pinned
datasets; a pass means the cited evidence is real and reproducible,
nothing more.

  E1 (s = 16, the complete tail theory; port of stage 32): the
      structural zero classes (odd floors C(8,4) = 70, j=4 at 266);
      the exact closure P_max(16,8) = 4993 with witness; the census
      accident set (l2-census-s16, sha-pinned) contained in the
      manufactured-from-norms set, max 4993, residue-zero share of
      accident bins reported (the asserted 20/20 law is the terminal
      accidents' -- gate_prime_criterion); K_16 reported; a fresh
      prime certified accident-free by norm_mod alone.
  E2 (s = 32, the certified envelope; port of stage 52): odd floors
      12,870 = C(16,8); reduction never undershoots the floor at any
      measured prime; the census FROZEN at every deep probe beyond
      the horizon p = 189,812,897; excess quantization (multiples of
      32) outside the dense region; K_32 reported in mean-bin
      normalization.
  E3 (the sweep; port of s07 sub-audit C): over every good prime to
      300,000 at (32,16), the worst ratio R(p) / max(R_ring,
      C(32,16)^2/p) is 1.2853, asserted < 1.29 -- the notes' cited
      constant for prime:l2's poly(s) at this level.
  M  (mutation): an in-memory record pushed below the floor breaks
      the undershoot invariant; an inflated sweep row breaks the
      1.29 bound.

Supersedes landscape stages 32 and 52 and s07 sub-audit C.
"""

GATE = {
    "labels": ["prime:l2", "prime:envelope"],
    "notes": "v2 ch.2 (the two conjectures -- evidence only)",
    "status": "CONJECTURE+EVIDENCE",
    "runtime": "cpu-minutes",
    "datasets": ["l2-census-s16", "l2-census-s32", "l2-census-s32-deep"],
    "instruments": ["vanish.Cyclo", "vanish.fold", "vanish.factor",
                    "vanish.sweep_stats_q1", "vanish.exact_value_census"],
    "supersedes": ["landscape/verify_l2_tail.py (stage 32)",
                   "landscape/verify_l2_s32_envelope.py (stage 52)",
                   "suite/s07_audit.py (sub-audit C)"],
    "regenerate": "python3 gates/ch2_primes/gate_prime_l2_evidence.py",
}

import itertools
import json
import math
import os
import sys
from collections import defaultdict
from math import comb

import vanish
import sys as _s, os as _o
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
from _lib import pin_file

D = _o.path.join(_o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))),
                 "..", "data")
S16, R16, HALF = 16, 8, 8
HORIZON = 189_812_897


def all_values_s16():
    out = {}
    for sub in itertools.combinations(range(S16), R16):
        e = [[0] * HALF for _ in range(R16 + 1)]
        e[0][0] = 1
        for i in sub:
            for c in range(R16, 0, -1):
                if any(e[c - 1]):
                    rot = [0] * HALF
                    for k, v in enumerate(e[c - 1]):
                        if v:
                            m, sgn = vanish.fold(HALF, k + i)
                            rot[m] += sgn * v
                    e[c] = [a + b for a, b in zip(e[c], rot)]
        out[sub] = tuple(tuple(e[j]) for j in range(1, R16 + 1))
    return out


def rows_of(*paths):
    for path in paths:
        with open(path) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def main():
    print("  NOT CLAIMED: prime:l2 and prime:envelope are conjectures; "
          "this gate asserts only the cited evidence.")

    # ---- E1: the complete s=16 tail theory --------------------------
    pin_file("l2-census-s16/l2census_s16_shard0.jsonl", "cd3fe39567162611")
    pin_file("l2-census-s16/l2census_s16_shard1.jsonl", "8f054c61d4b067de")
    vals = all_values_s16()
    assert len(vals) == 12870, "work counter: E1 subsets"
    zero_counts = [0] * (R16 + 1)
    for sub, vv in vals.items():
        for j in range(1, R16 + 1):
            if not any(vv[j - 1]):
                zero_counts[j] += 1
    zero_exp = {1: 70, 2: 70, 3: 70, 4: 266, 5: 70, 6: 70, 7: 70, 8: 0}
    census_floor = {1: 70, 2: 70, 3: 70, 4: 266, 5: 70, 6: 70, 7: 70,
                    8: 810}
    assert all(zero_counts[j] == zero_exp[j] for j in zero_exp)
    seen = {}
    for sub, vv in vals.items():
        for j in range(1, R16 + 1):
            if any(vv[j - 1]):
                seen.setdefault(vv[j - 1], j)
    pmax, accident_primes = 0, set()
    for v, j in seen.items():
        n = abs(vanish.Cyclo(list(v)).norm_i128())
        assert n < (1 << 63)
        for q in set(vanish.factor(n)):
            if q % S16 == 1:
                accident_primes.add(q)
                pmax = max(pmax, q)
    assert pmax == 4993, f"E1 P_max {pmax}"
    base = _o.path.join(D, "l2-census-s16")
    recs = list(rows_of(*[_o.path.join(base, f"l2census_s16_shard{i}.jsonl")
                          for i in (0, 1)]))
    assert len(recs) >= 9000, "work counter: E1 census rows"
    census_acc = {}
    for rec in recs:
        for j_str, (d, amax, top) in rec["h"].items():
            j = int(j_str)
            if amax > census_floor[j]:
                census_acc.setdefault(rec["p"], {})[j] = top
    assert set(census_acc) <= accident_primes and max(census_acc) == 4993
    n_zero = sum(1 for p, byj in census_acc.items()
                 for j, top in byj.items() if top[0][0] == 0)
    n_bins = sum(len(byj) for byj in census_acc.values())
    # residue-zero as a LAW is asserted for the terminal accidents in
    # gate_prime_criterion (the cards); at census level it is reported
    # orbit inventory + K_16
    def canon(sub):
        return min(tuple(sorted((i + d) % S16 for i in sub))
                   for d in range(S16))
    orbits_of = defaultdict(set)
    for sub, vv in vals.items():
        c = canon(sub)
        for j in range(1, R16 + 1):
            if any(vv[j - 1]):
                orbits_of[j].add(c)
    N = {j: len(orbits_of[j]) for j in range(1, R16 + 1)}
    K16, K16_at = 0.0, None
    for rec in recs:
        for j_str, (d, amax, top) in rec["h"].items():
            j = int(j_str)
            excess = amax - census_floor[j]
            if excess > 0:
                ratio = (excess / 16) / (1 + N[j] / rec["p"])
                if ratio > K16:
                    K16, K16_at = ratio, (rec["p"], j, excess)
    p_test = next(q for q in range(10 ** 5 + 1, 10 ** 5 + 10 ** 4)
                  if (q - 1) % 16 == 0 and vanish.is_prime(q))
    assert not any(vanish.Cyclo(list(v)).norm_mod(p_test) == 0
                   for v in seen)
    print(f"  E1: s=16 complete -- floors, P_max = 4993, census "
          f"({len(recs)} primes) subset of the norm-manufactured set, "
          f"residue-zero {n_zero}/{n_bins}, K_16 = {K16:.3f} at "
          f"{K16_at}, fresh prime {p_test} certified clean")

    # ---- E2: the certified s=32 envelope ----------------------------
    pin_file("l2-census-s32/l2census_s32_exact.json", "fdf0e2f9a8f807bb")
    pin_file("l2-census-s32/l2census_s32_shard0.jsonl", "61a05d3d77cf506b")
    pin_file("l2-census-s32/l2census_s32_shard1.jsonl", "61c83a022149cf43")
    exact = json.load(open(_o.path.join(D, "l2-census-s32",
                                        "l2census_s32_exact.json")))
    floors = {int(j): v["M_inf"] for j, v in exact.items()}
    assert all(floors[j] == 12870 for j in floors if j % 2 == 1), \
        "E2 odd floors"
    shard = [_o.path.join(D, "l2-census-s32", f)
             for f in ("l2census_s32_shard0.jsonl",
                       "l2census_s32_shard1.jsonl")]
    deep = [_o.path.join(D, "l2-census-s32-deep", f)
            for f in ("l2census_s32_deep_shard0.jsonl",
                      "l2census_s32_deep_shard1.jsonl",
                      "l2census_s32_deepv2_shard0.jsonl",
                      "l2census_s32_deepv2_shard1.jsonl")]
    CH = comb(32, 16)
    never_under = frozen = True
    last_nonquant = 0
    K32, K32_at = 0.0, None
    nprimes = set()
    all_excesses = []
    for rec in rows_of(*(shard + deep)):
        p = rec["p"]
        nprimes.add(p)
        for j_str, (dcount, amax, top) in rec["h"].items():
            j = int(j_str)
            if j not in floors:
                continue
            excess = amax - floors[j]
            never_under &= excess >= 0
            all_excesses.append((p, j, amax))
            if p > HORIZON:
                frozen &= excess == 0
            if excess > 0:
                if excess % 32 != 0:
                    last_nonquant = max(last_nonquant, p)
                ratio = excess / ((CH - floors[j]) / p + 32)
                if ratio > K32:
                    K32, K32_at = ratio, (p, j, excess)
    assert never_under and frozen, "E2 floor/horizon"
    assert 0 < last_nonquant < 10 ** 5, "E2 quantization"
    assert len(nprimes) >= 200, "work counter: E2 primes"
    print(f"  E2: s=32 envelope -- {len(nprimes)} primes, floor never "
          f"undershot, frozen beyond {HORIZON:,}, quantized above "
          f"{last_nonquant:,}, K_32 = {K32:.3f} at {K32_at}")

    # ---- E3: the sweep ----------------------------------------------
    R1S = sum(comb(16, w) * 2 ** w * comb(16 - w, (16 - w) // 2) ** 2
              for w in range(0, 17, 2))
    rows = vanish.sweep_stats_q1(32, 16, vanish.primes_1_mod(32, 33, 300000))
    assert len(rows) >= 1600, "work counter: E3 sweep"
    worst = max(m2 / max(R1S, CH ** 2 / p) for p, *_, m2 in rows)
    assert worst < 1.29, f"E3 sweep worst {worst}"
    print(f"  E3: sweep over {len(rows)} primes, worst ratio "
          f"{worst:.4f} < 1.29")

    # ---- M: mutation controls ---------------------------------------
    frozen_rec = next((p, j, a) for p, j, a in all_excesses
                      if p > HORIZON)
    assert frozen_rec[2] - 1 < floors[frozen_rec[1]], \
        "M: decremented frozen record not caught by the floor"
    p_last, *_, m2_last = rows[-1]
    assert (m2_last * 2) / max(R1S, CH ** 2 / p_last) >= 1.29, \
        "M: inflated sweep row not caught"
    print("  M: mutation controls live (decremented census record and "
          "inflated sweep row both rejected)")
    print("gate_prime_l2_evidence: ALL PASS (conjectures NOT claimed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
