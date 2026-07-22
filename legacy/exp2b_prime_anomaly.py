"""
Experiment 2b: explain the non-monotone prime anomaly from Experiment 2.

Hypothesis H4: over F_p, bucket sizes are governed by the reduction ideal
  I_p = ker(Z[zeta_16] -> F_p, zeta -> w).
Two structural classes with e_1 values lam, lam' merge mod p iff lam - lam' in I_p.
Since all subset e_1 values have coordinates in {-1,0,1} (Exp 2), the merged bucket
at 0 should be EXACTLY

    bucket_p(0) = sum over eps in {-1,0,1}^8 with sum_i eps_i w^i = 0 (mod p)
                  of C(z(eps), (r - (8 - z(eps)))/2)   [0 if infeasible]

and inflation happens iff I_p contains a nonzero {-1,0,1}-vector ("short ideal
vector"), NOT merely iff p is small. Verify against exhaustive enumeration, and
report the short vectors found for the anomalous primes p = 193, 353, 577.
"""

import sys
from itertools import product
from math import comb

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from useful_families import buckets_fp, subgroup, primes_1_mod

s, r = 16, 8
half = s // 2

print(f"{'p':>7} {'bucket0':>8} {'pred':>8} {'match':>6} {'#short':>7}  sample short kernel vectors")
for p in primes_1_mod(s, 14, start=16):
    els = subgroup(p, s)
    w = els[1]
    kernel = []
    for eps in product((-1, 0, 1), repeat=half):
        if any(eps) and sum(e * pow(w, i, p) for i, e in enumerate(eps)) % p == 0:
            kernel.append(eps)

    def class_size(eps):
        z = eps.count(0)
        rem = r - (half - z)
        return comb(z, rem // 2) if rem >= 0 and rem % 2 == 0 else 0

    pred0 = class_size((0,) * half) + sum(class_size(e) for e in kernel)
    actual0 = buckets_fp(p, s, r, 1).get((0,), 0)
    nz = min(len(kernel), 4)
    print(f"{p:>7} {actual0:>8} {pred0:>8} {str(actual0 == pred0):>6} {len(kernel):>7}  "
          f"{kernel[:2] if kernel else '-'}")
