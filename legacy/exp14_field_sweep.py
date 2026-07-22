"""
Experiment 14: field-size sweep in the conjecture's regime (n fixed, p grows).

Testbed: RS[F_p, L=G, k=3], n = s = 16 (m=1), p = 1 mod 16. Rate 3/16,
capacity radius = 13/16 (dmin fraction), Johnson ~ 9.07/16. Radii derr = 12, 11, 10
(deficit 1, 2, 3 points; all far beyond Johnson). For radius derr: r = 16 - derr,
minimal usefulness q = r - k (window (r-q-1)m < k).

Per (p, derr):
  M_struct   : ladder value C(16/2^t - [r0!=0], floor(r/2^t)), t = ceil(log2(q+1))
  pigeon     : C(16, r) / p^q (average bucket)
  max_bucket : exact max over (e_1..e_q) buckets, enumerating all C(16,r) subsets
  fam_cw     : # distinct codewords the max bucket yields (Lemma C.5 family)
  true_list  : exact |Lambda(f_bucket, derr)| by scanning ALL p^3 codewords
  hc         : hill-climb best over random/word starts (only for p <= 120)

Question: does true max-list behavior collapse to the structural ladder as p grows
(conjecture's '|F| large' hypothesis), and is the extremal list EXACTLY the family
(no stray codewords) at large p?
"""
import numpy as np
from itertools import combinations
from math import comb, log2
import sys

sys.path.insert(0, "/Users/prashanth/Desktop/Research/cryptography/proximity_explorations/useful_families")
from useful_families import subgroup, is_prime

n, k = 16, 3
PRIMES = [p for p in range(17, 360, 16) if is_prime(p)]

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
      f"{'famcw':>6} {'truelist':>9} {'extras':>7} {'hc':>5}")

for p in PRIMES:
    G = sorted(subgroup(p, 16))
    L = np.array(G, dtype=np.int64)
    # all p^3 codewords
    V = np.stack([(L ** j) % p for j in range(k)], axis=1).astype(np.int64)
    cf = np.array(np.meshgrid(*[range(p)] * k, indexing="ij")).reshape(k, -1).T
    # build in batches to bound memory
    def true_list_size(fv, derr):
        cnt = 0
        B = 2_000_000
        for i in range(0, cf.shape[0], B):
            block = (cf[i:i + B] @ V.T) % p
            cnt += int(((block != fv[None, :]).sum(axis=1) <= derr).sum())
        return cnt

    def list_size_hc(fv, derr):
        # only used for small p (full CW in memory)
        return int(((CWfull != fv[None, :]).sum(axis=1) <= derr).sum())

    CWfull = None
    if p <= 120:
        CWfull = (cf @ V.T) % p

    for derr in (12, 11, 10):
        r = n - derr
        q = r - k
        buckets = {}
        for S in combinations(G, r):
            buckets.setdefault(esym(S, q, p), []).append(S)
        key, fam = max(buckets.items(), key=lambda kv: len(kv[1]))
        # word f from lambdas
        lam = [1] + list(key)
        fv = np.zeros(n, dtype=np.int64)
        for i in range(q + 1):
            sign = -1 if i % 2 else 1
            fv = (fv + sign * lam[i] * np.array([pow(x, r - i, p) for x in G],
                                                dtype=np.int64)) % p
        # distinct codewords from family
        cws = set()
        for S in fam:
            vs = np.ones(n, dtype=np.int64)
            for a in S:
                vs = vs * ((L - a) % p) % p
            cws.add(tuple(((fv - vs) % p).tolist()))
        tl = true_list_size(fv, derr)
        hc = ""
        if CWfull is not None:
            rng = np.random.default_rng(3)
            best = 0
            for trial in range(10):
                f = (fv.copy() if trial == 0
                     else rng.integers(p, size=n).astype(np.int64))
                cur = list_size_hc(f, derr)
                improved = True
                while improved:
                    improved = False
                    for i in rng.permutation(n):
                        old = f[i]
                        for val in range(p):
                            if val == old:
                                continue
                            f[i] = val
                            sz = list_size_hc(f, derr)
                            if sz > cur:
                                cur, old, improved = sz, val, True
                            else:
                                f[i] = old
                best = max(best, cur)
            hc = str(best)
        print(f"{p:>5} {derr:>5} {q:>2} {ladder(16, r, q):>8} "
              f"{comb(16, r) / p ** q:>8.2f} {len(fam):>7} {len(cws):>6} "
              f"{tl:>9} {tl - len(cws):>7} {hc:>5}", flush=True)
