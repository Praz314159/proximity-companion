"""
Experiment 19: L^2 moments, the structural pair-collision formula, and the
kernel-emptiness threshold -- groundwork for the almost-all-primes theorems.

(a) FORMULA CHECK. R1_struct(s, r) := #{(S,T) r-subsets of mu_s : e_1(S) = e_1(T)
    in Z[zeta_s]} should equal  sum_w C(s/2,w) 2^w C(s/2-w, (r-w)/2)^2  over
    w = r mod 2. Verify by exact enumeration (s = 8, 16 all r; s = 32, r = 4, 6).

(b) MOMENT LANDSCAPE. Across the s = 32, r = 16 prime sweep: R1(p) = sum_l N(l)^2
    from the bucket DP; check R1(p) ~ max(R1_struct, C(s,r)^2/p) * O(1), and how
    lossy the L2 sup-bound  max N <= sqrt(R1)  is vs the true max.

(c) KERNEL EMPTINESS (T2 test). At s = 16: D_p := #{v in [-2,2]^8 \ 0 :
    sum v_i w^i = 0 mod p}. Prediction: E[D_p] ~ 5^8 * poly / p, so the fraction
    of primes with D_p = 0 should approach 1 around p >> 5^8 = 390625. Measure
    the fraction in dyadic ranges 2^13 .. 2^24. (D_p = 0 ==> every bucket exactly
    structural -- proven, not sampled.)
"""
import numpy as np
from math import comb
from itertools import combinations
import sys

sys.path.insert(0, "/Users/prashanth/Desktop/Research/cryptography/proximity_explorations/useful_families")
from useful_families import subgroup, is_prime, vanishing_top_coeffs_zeta

print("(a) structural pair-collision formula")
for s, rs in ((8, range(2, 5)), (16, range(2, 9)), (32, (4, 6))):
    for r in rs:
        from collections import Counter
        cnt = Counter()
        for S in combinations(range(s), r):
            cnt[vanishing_top_coeffs_zeta(S, 1, s)] += 1
        R1_enum = sum(v * v for v in cnt.values())
        R1_form = sum(comb(s // 2, w) * 2 ** w * comb(s // 2 - w, (r - w) // 2) ** 2
                      for w in range(r % 2, min(r, s // 2) + 1, 2)
                      if (r - w) // 2 <= s // 2 - w)
        print(f"  s={s:>2} r={r}: enum={R1_enum:>14} formula={R1_form:>14} "
              f"{'OK' if R1_enum == R1_form else 'MISMATCH'}")

print("\n(b) moment landscape at s=32, r=16")
s, r = 32, 16
Cs = comb(s, r)
R1s = sum(comb(16, w) * 2 ** w * comb(16 - w, (16 - w) // 2) ** 2
          for w in range(0, 17, 2))
print(f"  R1_struct = {R1s:.4e} = C(s,r)^2 * {R1s / Cs**2:.3e} "
      f"(heuristic (3/8)^16 = {(3/8)**16:.3e}); sqrt(R1_struct) = {R1s**0.5:.4e} "
      f"vs M0 = {comb(16,8)}")
print(f"  {'p':>8} {'R1(p)':>12} {'max(R1s,C^2/p)':>15} {'R1ratio':>8} "
      f"{'maxN':>9} {'sqrtR1':>11} {'L2loss':>7}")

def bucket_dist(p, s, r):
    G = subgroup(p, s)
    T = np.zeros((r + 1, p), dtype=np.int64)
    T[0, 0] = 1
    c = 0
    for g in G:
        c += 1
        for j in range(min(c, r), 0, -1):
            T[j] += np.roll(T[j - 1], g)
    return T[r]

for p in (97, 257, 577, 1153, 3457, 7489, 19073, 47041, 89633, 180001):
    if not is_prime(p) or (p - 1) % s:
        continue
    N = bucket_dist(p, s, r).astype(np.float64)
    R1p = float((N * N).sum())
    ref = max(R1s, Cs ** 2 / p)
    maxN = float(N.max())
    print(f"  {p:>8} {R1p:>12.4e} {ref:>15.4e} {R1p / ref:>8.3f} "
          f"{maxN:>9.0f} {R1p**0.5:>11.4e} {R1p**0.5 / maxN:>7.2f}")

print("\n(c) kernel emptiness at s=16: fraction of primes with D_p = 0")
half = 8
vecs = np.array(np.meshgrid(*[range(-2, 3)] * half, indexing="ij")).reshape(half, -1).T
vecs = vecs[np.any(vecs != 0, axis=1)]          # 5^8 - 1 nonzero vectors
print(f"  ({vecs.shape[0]} nonzero vectors in [-2,2]^8; 5^8 = {5**8})")
for lo, hi in ((2**13, 2**14), (2**15, 2**16), (2**17, 2**18), (2**19, 2**20),
               (2**21, 2**22), (2**23, 2**24)):
    tot = empt = 0
    Dsum = 0
    p = lo + (1 - lo) % 16
    while p <= hi and tot < 40:
        if is_prime(p):
            w = subgroup(p, 16)[1]
            pows = np.array([pow(w, i, p) for i in range(half)], dtype=np.int64)
            vals = (vecs @ pows) % p
            D = int((vals == 0).sum())
            tot += 1
            empt += (D == 0)
            Dsum += D
        p += 16
    print(f"  p ~ 2^{int(np.log2(lo)):>2}: {empt}/{tot} primes accident-free, "
          f"mean D_p = {Dsum / max(tot,1):>8.2f} "
          f"(predicted ~5^8/p = {5**8 / lo:.2f})")
