"""
Experiment 25: the [-2,2] bad set at s = 32, weights <= 8 (max-lambda closure).

Class merges between arbitrary +-1 classes require kernel vectors with
coefficients in [-2,2]; their norms obey N(v) <= (sum v_i^2)^8 <= (4w)^8, so a
weight-w [-2,2] vector can only live at p <= (4w)^8 (1.1e12 at w = 8).
Enumerate all [-2,2] vectors of weight <= 8 (sum_w C(16,w) 4^w ~ 1.04e9),
compute norms, factor unique values, save prime -> weight -> vector count.
Output: data/badset2_s32.json.
"""
import json, os
import numpy as np
from itertools import combinations
import vanish

half = 16
zp = np.exp(2j * np.pi * np.outer(np.arange(half), np.arange(1, 32, 2)) / 32)
COEFS = np.array([-2, -1, 1, 2], dtype=np.int64)

uniq = {}
for w in range(1, 9):
    combos = np.array(list(combinations(range(half), w)), dtype=np.int64)
    # coefficient patterns: 4^w
    pats = np.array(np.meshgrid(*[COEFS] * w, indexing="ij")).reshape(w, -1).T
    zsel = zp[combos]                       # (C, w, 16)
    B = max(1, 40_000_000 // pats.shape[0])
    per_w = {}
    for i in range(0, combos.shape[0], B):
        emb = np.einsum("cwk,pw->cpk", zsel[i:i + B], pats.astype(np.complex128))
        n = np.rint(np.abs(np.prod(emb, axis=2))).astype(np.int64).ravel()
        vals, cnts = np.unique(n, return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            per_w[v] = per_w.get(v, 0) + c
    for v, c in per_w.items():
        uniq.setdefault(v, {})[w] = c
    print(f"w={w}: max norm {max(per_w):,}, unique so far {len(uniq):,}", flush=True)

prime_map = {}
for n, wc in uniq.items():
    if n <= 1:
        continue
    for p in set(vanish.factor(int(n))):
        if p > 32 and (p - 1) % 32 == 0:
            e = prime_map.setdefault(p, {})
            for w, c in wc.items():
                e[w] = e.get(w, 0) + c
print(f"[-2,2] w<=8 bad set: {len(prime_map):,} primes; "
      f"largest {max(prime_map):,}")
os.makedirs("data", exist_ok=True)
with open("data/badset2_s32.json", "w") as f:
    json.dump({"primes": {str(p): wc for p, wc in prime_map.items()}}, f)
print("saved data/badset2_s32.json")
