"""Lean continuation of exp14: p >= 113, no hill-climb (bucket/exactness columns only)."""
import numpy as np
from itertools import combinations
from math import comb
import sys

sys.path.insert(0, "/Users/prashanth/Desktop/Research/cryptography/proximity_explorations/useful_families")
from useful_families import subgroup, is_prime

n, k = 16, 3
PRIMES = [p for p in range(113, 460, 16) if is_prime(p)]

def ladder(s, r, q):
    t = 0
    while 2 ** t - 1 < q:
        t += 1
    b, r0 = divmod(r, 2 ** t)
    return comb(s // 2 ** t - (1 if r0 else 0), b)

def esym(S, q, p):
    e = [1] + [0] * q
    c = 0
    for a in S:
        c += 1
        for i in range(min(c, q), 0, -1):
            e[i] = (e[i] + a * e[i - 1]) % p
    return tuple(e[1:])

print(f"{'p':>5} {'derr':>5} {'q':>2} {'Mstruct':>8} {'pigeon':>8} {'maxbkt':>7} "
      f"{'truelist':>9} {'extras':>7}")
for p in PRIMES:
    G = sorted(subgroup(p, 16))
    L = np.array(G, dtype=np.int64)
    V = np.stack([(L ** j) % p for j in range(k)], axis=1).astype(np.int64)
    cf = np.array(np.meshgrid(*[range(p)] * k, indexing="ij")).reshape(k, -1).T
    for derr in (12, 11, 10):
        r = n - derr
        q = r - k
        buckets = {}
        for S in combinations(G, r):
            key = esym(S, q, p)
            buckets[key] = buckets.get(key, 0) + 1
            # keep one witness family for the max later
        key, mx = max(buckets.items(), key=lambda kv: kv[1])
        fam = [S for S in combinations(G, r) if esym(S, q, p) == key]
        lam = [1] + list(key)
        fv = np.zeros(n, dtype=np.int64)
        for i in range(q + 1):
            sign = -1 if i % 2 else 1
            fv = (fv + sign * lam[i] * np.array([pow(x, r - i, p) for x in G],
                                                dtype=np.int64)) % p
        cws = set()
        for S in fam:
            vs = np.ones(n, dtype=np.int64)
            for a in S:
                vs = vs * ((L - a) % p) % p
            cws.add(tuple(((fv - vs) % p).tolist()))
        cnt = 0
        B = 4_000_000
        for i in range(0, cf.shape[0], B):
            blk = (cf[i:i + B] @ V.T) % p
            cnt += int(((blk != fv[None, :]).sum(axis=1) <= derr).sum())
        print(f"{p:>5} {derr:>5} {q:>2} {ladder(16, r, q):>8} "
              f"{comb(16, r) / p ** q:>8.3f} {mx:>7} {cnt:>9} {cnt - len(cws):>7}",
              flush=True)
