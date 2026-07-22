"""
Experiment 30: conditional-count anatomy of ALL orbit-driven q=2 survivors.

For every q=2 survivor prime in the orbit regime (p >= 3000, where pigeonhole
can't explain survival), run the exp29 squares-recursion dissection and record
each kernel class's conditional sub-count cnt(eps) = #{J in A_eps : sum J =
e2(T) mod p}. Lemma-design question: are counts O(1) universally? constant per
(weight, orbit) across primes (=> structural identities, provable once)? or
prime-fluctuating (=> second-order accident bound needed)?
"""
import json
from itertools import combinations, product
from collections import defaultdict
from math import comb
import vanish

S, R, half = 32, 16, 16
qax = {int(k): v for k, v in json.load(open("../data/qaxis_s32.json")).items()}
surv = sorted(p for p, row in qax.items() if row["2"] > 70 and p >= 3000)
print(f"orbit-regime q=2 survivors: {len(surv)}")

def dissect(p):
    G = vanish.subgroup(p, S)
    pows = [pow(G[1], i, p) for i in range(half)]
    eta = [pow(G[1], 2 * j, p) for j in range(half)]
    A8 = defaultdict(list)
    for c in product((-1, 0, 1), repeat=8):
        A8[sum(ci * pows[i] for i, ci in enumerate(c)) % p].append(c)
    out, tot = [], 0
    for c in product((-1, 0, 1), repeat=8):
        v = sum(ci * pows[i + 8] for i, ci in enumerate(c)) % p
        for a in A8.get((p - v) % p, []):
            eps = a + c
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
            cnt = sum(1 for J in combinations(A, m) if sum(J) % p == e2T)
            if wt > 0 and cnt:
                out.append((wt, cnt))
            tot += cnt
    return tot, out

agg = {}
maxcnt = 0
for p in surv:
    tot, rows = dissect(p)
    ok = tot == qax[p]["2"]
    hist = defaultdict(lambda: defaultdict(int))
    for wt, cnt in rows:
        hist[wt][cnt] += 1
        maxcnt = max(maxcnt, cnt)
    agg[p] = {"total": tot, "verified": ok,
              "hist": {w: dict(h) for w, h in hist.items()}}
    print(f"p={p}: q2 bucket {tot} {'OK' if ok else 'MISMATCH'}; "
          f"per-weight count-histograms { {w: dict(h) for w, h in hist.items()} }",
          flush=True)
json.dump(agg, open("../data/exp30_survivors.json", "w"))
bad = [p for p, a in agg.items() if not a["verified"]]
print(f"\nverified {len(surv)-len(bad)}/{len(surv)}; max conditional count "
      f"observed anywhere = {maxcnt}")
