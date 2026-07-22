"""
Experiment 28: the q >= 2 inflation landscape at FULL scale (s = 32, r = 16).

Previously the q-axis was measured at 4 primes; the worst conjecture ratios
(3.51 at (3457, q=2), 2.97 at (97, q=4)) are the only data pressuring the
bucket conjecture's poly(s) error form. Here: exact rung buckets at q = 2, 3, 4
across ALL 23,194 bad-set primes (p-independent MitM; tables built once per
prime via buckets_e) + the q=1 value for reference. Outputs the ratio
landscape r_q(p) = bucket_q / (M_struct(q) + C(32,16)/p^q), its per-q worst
cases, and the survival fraction (how many q=1 accident orbits survive e_2..).
Saves data/qaxis_s32.json for dissection + visualization.
"""
import json
from math import comb
import vanish

S, R = 32, 16
CS = comb(32, 16)
bad = sorted(int(p) for p in
             json.load(open("../data/badset_s32.json"))["primes"])
MS = {q: vanish.m_struct(S, R, q) for q in (1, 2, 3, 4)}
rows = vanish.rung_buckets_many(S, R, [1, 2, 3, 4], bad)   # round-3 API
out = {p: {q: b for q, b in zip((1, 2, 3, 4), bs)} for p, bs in rows}
worst = {q: (0.0, 0) for q in (2, 3, 4)}
for p, row in out.items():
    for q in (2, 3, 4):
        ratio = row[q] / (MS[q] + CS / p**q)
        if ratio > worst[q][0]:
            worst[q] = (ratio, p)
json.dump(out, open("../data/qaxis_s32.json", "w"))
print("FINAL worst ratios:")
for q, (r, pp) in worst.items():
    b = out[pp][q]
    print(f"  q={q}: ratio {r:.3f} at p={pp} (bucket {b}, M_struct {MS[q]}, "
          f"pigeon {CS/pp**q:.3g})")
# survival: among primes with q=1 inflation, fraction where q=2 rung bucket
# still exceeds M_struct(2)
infl1 = [p for p, row in out.items() if row[1] > 12870]
surv2 = sum(1 for p in infl1 if out[p][2] > MS[2])
print(f"q=1-inflated primes: {len(infl1)}; of those, q=2-still-inflated: "
      f"{surv2} ({surv2/max(1,len(infl1)):.1%})")
