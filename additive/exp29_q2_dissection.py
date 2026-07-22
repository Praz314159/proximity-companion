"""
Experiment 29: dissect the q=2 champion (p=5857, bucket 454) via the squares
recursion, and test the recursion law on the survivor population.

Squares recursion (Theorem C machinery): for S with e1(S)=0, S = T(eps) u
pairs(J), and e2(S) = e2(T) - e1(J~) where J~ lives in mu_16 (eta = zeta^2).
So bucket_{q=2}(0,0) = sum over kernel eps-classes of
  #{ J subset A_eps, |J|=(16-w)/2 : sum_{j in J} eta^j = e2(T) mod p }
— a q=1-type sub-bucket on (a subset of) mu_16. PREDICTION: q=2 inflation at
s=32 is driven by q=1 accidents at s=16; the 164 survivors should be s=16
bad-set primes.
"""
import json
from itertools import combinations, product
from math import comb
import vanish

S, R, p = 32, 16, 5857
G = vanish.subgroup(p, S)
w1 = G[1]
half = 16
pows = [pow(w1, i, p) for i in range(half)]
eta = [pow(w1, 2 * j, p) for j in range(half)]   # mu_16 as eta^j, j in [0,16)

# kernel eps via MitM over coordinate halves
from collections import defaultdict
A8 = defaultdict(list)
for c in product((-1, 0, 1), repeat=8):
    v = sum(ci * pows[i] for i, ci in enumerate(c)) % p
    A8[v].append(c)
kernel = []
for c in product((-1, 0, 1), repeat=8):
    v = sum(ci * pows[i + 8] for i, ci in enumerate(c)) % p
    for a in A8.get((p - v) % p, []):
        kernel.append(a + c)
print(f"kernel eps vectors: {len(kernel)} (incl. zero)")

total, rows = 0, []
for eps in kernel:
    wt = sum(1 for e in eps if e)
    if (R - wt) % 2 or wt > R:
        continue
    T = [(pows[i] if e > 0 else p - pows[i]) for i, e in enumerate(eps) if e]
    e2T = 0
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            e2T = (e2T + T[i] * T[j]) % p
    A = [eta[i] for i, e in enumerate(eps) if e == 0]
    m = (R - wt) // 2
    cnt = sum(1 for Jset in combinations(A, m)
              if sum(Jset) % p == e2T % p)
    if cnt:
        rows.append((wt, cnt))
        total += cnt
prof = defaultdict(lambda: [0, 0])
for wt, cnt in rows:
    prof[wt][0] += 1
    prof[wt][1] += cnt
print(f"q=2 bucket reconstruction: {total} "
      f"(vanish says {vanish.bucket_e(p, S, R, vanish.rung_lambda_e(p, S, R, 2))})")
for wt in sorted(prof):
    n, c = prof[wt]
    print(f"  eps-weight {wt}: {n} classes contribute, sub-bucket mass {c}")

# the recursion law: mu_16 zero-bucket at p (s=16 accidents)
d16 = vanish.dist_stats_q1(p, 16, 8)
print(f"\nmu_16 level at p={p}: zero-class bucket via dist: max={d16[0]}, "
      f"structural C(8,4)=70 -> s=16 accidents present: {d16[0] > 70}")

# population test: are q=2 survivors s=16 bad-set primes?
qax = {int(k): v for k, v in json.load(open("../data/qaxis_s32.json")).items()}
surv = [q for q, row in qax.items() if row["2"] > 70]
res = vanish.sweep_stats_q1(16, 8, sorted(surv))
infl16 = sum(1 for _, mx, *_ in res if mx > 70)
print(f"q=2 survivors: {len(surv)}; with s=16-level accidents (max16 > 70): "
      f"{infl16} ({infl16/len(surv):.0%})")
