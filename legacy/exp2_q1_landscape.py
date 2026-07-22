"""
Experiment 2: the q=1 landscape for s = 16 (power-of-two, SNARK-relevant shape).

Hypotheses under test:
  H1 (structural optimum): over Z[zeta_16], the largest bucket {S : e_1(S) = lambda}
     for r=8 is exactly the antipodal family: size C(8,4)=70, uniquely at lambda=0.
     More precisely, since {zeta^0..zeta^7} is a Q-basis, every lambda has a unique
     representation sum eps_i * zeta^i with eps in {-1,0,1}, and the bucket size is
     C(z, (r - (8 - z))/2) where z = #{i : eps_i = 0} (0 if parity/size infeasible).
  H2 (arithmetic accidents): over F_p the max bucket exceeds 70 for small p and
     decays toward the structural value 70 as p grows; the excess should track the
     "pigeonhole floor" C(16,8)/p while p << C(16,8).
"""

import sys
from math import comb

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from useful_families import (buckets_fp, buckets_zeta, primes_1_mod,
                             antipodal_baseline)

s, q = 16, 1

for r in (8, 7, 6):
    print(f"\n=== s={s}, r={r}, q=1 ===")
    cnt, reps = buckets_zeta(s, r, q)
    top = cnt.most_common(8)
    print(f"Z[zeta_16]: #distinct e_1 values = {len(cnt)}, "
          f"antipodal baseline = {antipodal_baseline(s, r)}")
    for key, c in top:
        vec = key[0]
        # H1 predicted size from the eps-representation of lambda
        z = sum(1 for x in vec if x == 0)
        nonzero_ok = all(x in (-1, 0, 1) for x in vec)
        singles = s // 2 - z
        rem = r - singles
        pred = comb(z, rem // 2) if (nonzero_ok and rem >= 0 and rem % 2 == 0) else None
        print(f"  e1={vec}  count={c}  H1-pred={pred}  match={pred == c}")
    # full H1 check across every bucket
    bad = 0
    for key, c in cnt.items():
        vec = key[0]
        if not all(x in (-1, 0, 1) for x in vec):
            bad += 1  # H1 says such lambda shouldn't even occur as a subset sum? verify
            continue
        z = sum(1 for x in vec if x == 0)
        rem = r - (s // 2 - z)
        pred = comb(z, rem // 2) if (rem >= 0 and rem % 2 == 0) else 0
        if pred != c:
            print(f"  H1 VIOLATION: e1={vec} count={c} pred={pred}")
            bad += 1
    print(f"  H1 full check: {'PASSES on all buckets' if bad == 0 else f'{bad} anomalies'}")

# ---- F_p sweep (r=8) --------------------------------------------------------
r = 8
print(f"\n=== F_p sweep: s={s}, r={r}, q=1, C(16,8)={comb(16, 8)} ===")
print(f"{'p':>8} {'max bucket':>10} {'#values':>8} {'C(16,8)/p':>10} {'note'}")
ps = primes_1_mod(s, 14, start=16)
for p in ps:
    cnt = buckets_fp(p, s, r, q)
    mx = max(cnt.values())
    zero_bucket = cnt.get((0,), 0)
    print(f"{p:>8} {mx:>10} {len(cnt):>8} {comb(16, 8) / p:>10.1f} "
          f"bucket(0)={zero_bucket}")
