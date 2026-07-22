"""
Machine check of Theorem C: for s = 16 (r = 3..8, q = 1..6) and s = 32 (r = 3..6,
q = 1..4), the exact structural maximum max-bucket (Z[zeta_s] enumeration) must obey
    M_struct(s, r, q) <= C(s/2^t, floor(r/2^t)),  t = ceil(log2(q+1)),
and match the refined formula C(s/2^t - [r0!=0], floor(r/2^t)) (F4).
"""
import sys
from math import comb, ceil, log2

sys.path.insert(0, "/Users/prashanth/Desktop/Research/cryptography/proximity_explorations/useful_families")
from useful_families import buckets_zeta

ok = True
for s, rmax, qmax in ((16, 8, 6), (32, 6, 4)):
    for r in range(3, rmax + 1):
        for q in range(1, min(qmax, r - 1) + 1):
            cnt, _ = buckets_zeta(s, r, q)
            M = max(cnt.values())
            t = ceil(log2(q + 1))
            b, r0 = divmod(r, 2 ** t)
            bound = comb(s // 2 ** t, b)
            refined = comb(s // 2 ** t - (1 if r0 else 0), b)
            good = M <= bound
            match = M == refined
            ok &= good
            print(f"s={s:>2} r={r} q={q} t={t}: M_struct={M:>5}  boundC={bound:>5} "
                  f"refined={refined:>5}  bound_holds={good}  refined_exact={match}")
print("THEOREM C BOUND:", "HOLDS on all exhaustive data" if ok else "VIOLATED")
