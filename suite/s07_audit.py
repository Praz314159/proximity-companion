"""
s07 — THE standing scale-audit: one command re-verifies every live claim in
the notes (supersedes exp26/27). Run after any vanish upgrade; all lines must
PASS. Audits: (A) closure/anatomy law at all 23,194 bad-set primes + clean
controls [anatomy.tex]; (B) attack thresholds vs golden tables
[attack_thresholds.tex]; (C) L2 conjecture across the full sweep [moments.tex,
corrected bound 1.29]; (D) toy plateau law at s=32 [toy findings].
"""

import json, random
from math import comb
import vanish
from common import report, zero_bucket_prediction, DATA
import os

def run():
    S, R = 32, 16
    CS, R1S = comb(32, 16), sum(comb(16, w) * 2**w * comb(16 - w, (16 - w) // 2) ** 2
                                for w in range(0, 17, 2))
    checks = []

    # A: closure law, full bad set (parallel) + clean controls
    bad = {int(p): wc for p, wc in
           json.load(open(os.path.join(DATA, "badset_s32.json")))["primes"].items()}
    rows = vanish.decompose_many(S, R, sorted(bad))
    mism = sum(t != zero_bucket_prediction(bad[p]) for p, t, _ in rows)
    checks.append(("A: closure law, all bad-set primes", mism == 0,
                   f"{len(rows)} primes, {mism} mismatches"))
    random.seed(9)
    clean = []
    while len(clean) < 100:
        p = (random.randrange(2**31, 2**33) | 1)
        p += (1 - p) % 32
        if vanish.is_prime(p) and p not in bad:
            clean.append(p)
    bad_clean = sum(t != 12870 for _, t, _ in vanish.decompose_many(S, R, clean))
    checks.append(("A: clean controls == 12870", bad_clean == 0,
                   f"100 primes, {bad_clean} failures"))
    
    # B: attack thresholds vs goldens
    import numpy as np
    lam = 6 * np.log2(2130706433) - 128
    ok_b = (abs(vanish.attack_antipodal(1 << 21, 1 << 20, lam)[0] - 0.492188) < 1e-5
            and abs(vanish.attack_best(1 << 21, 1 << 20, lam)[0] - 0.4843755) < 1e-6
            and abs(vanish.attack_best(1 << 21, 1 << 20, 128.0)[0] - 0.496094) < 1e-5)
    checks.append(("B: attack thresholds (Tables 4/5 goldens)", ok_b, "3 pins"))
    # C + D: full sweep
    rows = vanish.sweep_stats_q1(S, R, vanish.primes_1_mod(32, 33, 300000))
    worst = max(m2 / max(R1S, CS**2 / p) for p, *_, m2 in rows)
    checks.append(("C: L2 conjecture, full sweep", worst < 1.29,
                   f"{len(rows)} primes, worst ratio {worst:.4f} (bound 1.29)"))
    CL = 21523361
    dev = max(abs(occ / p - min(1.0, CL / p)) for p, _, _, occ, _, _ in rows)
    checks.append(("D: toy plateau law at s=32", dev < 1e-9, f"max dev {dev:.2e}"))
    return report("s07_audit", checks)

import sys

if __name__ == "__main__":
    sys.exit(0 if run() else 1)
