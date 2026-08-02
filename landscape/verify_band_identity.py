"""Stage 44 — the master strata identity, the excess law, and the
certificate reformation (the C' probe's theorems; notes
sec:band-identity).

MASTER IDENTITY (proof: count (member, t-subset) incidences two
ways): over any word's list, with Z_t^(f) = firing t-subsets with f
full pairs and e_m = agreement excess of member m,

    Sum_f Z_t^(f)  =  Sum_m C(t + e_m, e_m),
    hence  L = Sum_f Z_t^(f) - Sum_m (C(t + e_m, e_m) - 1).

EXCESS LAW (measured, complete censuses at both levels): every
member has e in {0, 1}; hence L = Sum Z_t - t*N_1 EXACTLY.

Checks (dataset-gated):
  1. s=16, gamma-1 spectrum (certificate_probe.json): profiles all
     have e <= 1; Sum Z = 4790 = L + 9*N_1 = 3089 + 9*189.
  2. s=32 sign-flip complete anatomy (sf32_anatomy.json, GPU census
     of all 2674 members): profiles all e <= 1 (2592 threshold + 82
     excess-1, incl. 10 members at F=9); cross-checks the
     certificate-shootout truth column (F=3: 352, F=7: 464);
     Sum Z_t = 2592 + 82*18 = 4068 and L = 4068 - 17*82 = 2674
     EXACTLY: the t-level strata-sum certificate has slack 1.52x —
     the shootout's 20-245x was entirely the r-level near-member
     shell (the a = t-1 population, measured at ~4.27M), not
     certificate weakness.
"""
import json
import os
import sys
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    pr = json.load(open(os.path.join(
        HERE, '..', 'data', 'cell-spectrum-gamma1',
        'certificate_probe.json')))
    prof16 = {tuple(map(int, k.strip('()').split(','))): v
              for k, v in pr['profiles'].items()}
    ok1 = all(2 * F + u - 9 in (0, 1) for F, u in prof16)
    L16 = sum(prof16.values())
    Z16 = sum(n * comb(2 * F + u, 9) for (F, u), n in prof16.items())
    N1_16 = sum(n for (F, u), n in prof16.items()
                if 2 * F + u == 10)
    ok2 = (Z16 == L16 + 9 * N1_16 == 4790 and L16 == 3089
           and N1_16 == 189)

    an = json.load(open(os.path.join(
        HERE, '..', 'data', 'record-words-s32',
        'sf32_anatomy.json')))
    prof32 = {tuple(map(int, k.split(','))): v
              for k, v in an['profiles'].items()}
    ok3 = (an['n_members'] == 2674
           and all(2 * F + u - 17 in (0, 1) for F, u in prof32))
    Z32 = sum(n * comb(2 * F + u, 17)
              for (F, u), n in prof32.items())
    N1_32 = sum(n for (F, u), n in prof32.items()
                if 2 * F + u == 18)
    ok4 = Z32 == 2674 + 17 * N1_32 and N1_32 == 82 and Z32 == 4068
    # shootout truth cross-check
    sh = json.load(open(os.path.join(
        HERE, '..', 'data', 'certificate-shootout',
        'results.json')))
    truth = {int(F): d['truth'] for F, d in
             sh['machine1']['2674 (record, class 0, weights '
                            '-4/+4)'].items()}
    byF = {}
    for (F, u), n in prof32.items():
        byF[F] = byF.get(F, 0) + n
    ok5 = all(byF.get(F, 0) == truth[F]
              for F in truth if truth[F] > 0)

    checks = [("s16: all excesses in {0,1}", ok1),
              ("s16 identity: 4790 = 3089 + 9*189", ok2),
              ("s32: complete census 2674, excesses in {0,1}", ok3),
              ("s32 identity: 4068 = 2674 + 17*82 (slack 1.52x)",
               ok4),
              ("s32 profiles cross-check shootout truth", ok5)]
    fails = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        fails += 0 if ok else 1
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
