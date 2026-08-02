"""s01 — CLAIM: the quantized-ladder theorems (Theorems A + C, notes ladder.tex).
The rung family's bucket equals M_struct(s, r, q) exactly wherever the prime is
certified structural — for every rung level q = 1..8, from small certified
primes up to primes beyond 2^49. Supersedes legacy exp2-4, exp13, exp16.
Pass criteria: zero inequalities across the tested population."""
import vanish
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from _lib import report

def run(s=32, r=16):
    checks, bad = [], 0
    pops = {
        "certified small (tier<=2)": [p for p in vanish.primes_1_mod(s, 60000, 90000)
                                      if vanish.certify_q1(p, s, r)[0] <= 2][:25],
        ">2^49 tier-1": [],
    }
    cands = iter(vanish.primes_1_mod(s, 2**49 + 1, 2**49 + 10**6))
    while len(pops[">2^49 tier-1"]) < 25:
        q = next(cands)
        if vanish.certify_q1(q, s, r)[0] == 1:
            pops[">2^49 tier-1"].append(q)
    for label, ps in pops.items():
        n_bad = 0
        for p in ps:
            for q in range(1, 9):
                lam = vanish.rung_lambda_e(p, s, r, q)
                if vanish.bucket_e(p, s, r, lam) != vanish.m_struct(s, r, q):
                    n_bad += 1
        checks.append((f"rung == M_struct, q=1..8, {label}",
                       n_bad == 0, f"{len(ps)} primes x 8 rungs, {n_bad} failures"))
        bad += n_bad
    # ladder values themselves against exhaustively-verified pins
    pins = [(16, 8, 1, 70), (16, 8, 2, 6), (16, 5, 1, 21), (32, 16, 3, 70), (32, 6, 1, 560)]
    pinbad = sum(vanish.m_struct(a, b, c) != d for a, b, c, d in pins)
    checks.append(("M_struct formula pins", pinbad == 0, f"{len(pins)} pins, {pinbad} failures"))
    return report("s01_structural", checks)

import sys

if __name__ == "__main__":
    sys.exit(0 if run() else 1)
