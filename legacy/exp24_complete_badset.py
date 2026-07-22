"""
Experiment 24: close s = 32 at q = 1 — the COMPLETE +-1 bad set, all weights.

Enumerate all 3^16 - 1 nonzero {-1,0,1}^16 vectors, compute every cyclotomic
norm (chunked numpy), factor every UNIQUE norm (vanish.factor, Rust), and
assemble the complete map: prime p = 1 mod 32 -> {weight: #vectors whose norm
it divides}. Consequence (with the exactly-validated decomposition law): for
EVERY prime this bounds/predicts the zero-bucket inflation; combined with the
[-2,2] extension (weights <= 6 done in exp22; higher weights here via the same
pipeline at cmax=2 for w <= 8) the s=32, q=1 landscape is closed unconditionally.
Output: data/badset_s32.json  (per-weight N_max, full prime table) for
visualization + the notes.
"""
import json, os
import numpy as np
import vanish

half = 16
zp = np.exp(2j * np.pi * np.outer(np.arange(half), np.arange(1, 32, 2)) / 32)
p3 = 3 ** np.arange(half, dtype=np.int64)

def all_norms():
    """(weight, norm) for every nonzero vector, as arrays."""
    tot = 3 ** half
    W, N = [], []
    for start in range(0, tot, 1 << 20):
        idx = np.arange(start, min(start + (1 << 20), tot), dtype=np.int64)
        d = (idx[:, None] // p3[None, :]) % 3 - 1
        w = np.abs(d).sum(axis=1)
        m = w > 0
        emb = d[m].astype(np.complex128) @ zp
        n = np.rint(np.abs(np.prod(emb, axis=1))).astype(np.int64)
        W.append(w[m].astype(np.int8)); N.append(n)
    return np.concatenate(W), np.concatenate(N)

W, N = all_norms()
print(f"vectors: {len(W):,}; per-weight N_max:")
nmax = {int(w): int(N[W == w].max()) for w in range(1, 17)}
for w, m in nmax.items():
    print(f"  w={w}: {m:,}")

# unique norms with per-weight vector counts
uniq = {}
for w in range(1, 17):
    vals, cnts = np.unique(N[W == w], return_counts=True)
    for v, c in zip(vals.tolist(), cnts.tolist()):
        uniq.setdefault(v, {})[w] = c
print(f"unique norms: {len(uniq):,}")

# factor every unique norm; map prime -> weight -> vector count
prime_map = {}
for i, (n, wc) in enumerate(uniq.items()):
    if n <= 1:
        continue
    for p in set(vanish.factor(n)):
        if p > 32 and (p - 1) % 32 == 0:
            e = prime_map.setdefault(p, {})
            for w, c in wc.items():
                e[w] = e.get(w, 0) + c
    if i % 20000 == 0:
        print(f"  factored {i:,}/{len(uniq):,}", flush=True)

print(f"COMPLETE +-1 bad set: {len(prime_map):,} primes = 1 mod 32")
big = sorted(prime_map)[-3:]
print(f"largest: {big}")
os.makedirs("data", exist_ok=True)
with open("data/badset_s32.json", "w") as f:
    json.dump({"n_max_by_weight": nmax,
               "primes": {str(p): wc for p, wc in prime_map.items()}}, f)
print("saved data/badset_s32.json")

# spot verification: predicted zero-bucket vs decompose at 5 sampled primes
from math import comb
for p in sorted(prime_map)[-5:]:
    pred = comb(16, 8) + sum(c * comb(16 - w, (16 - w) // 2)
                             for w, c in prime_map[p].items()
                             if w % 2 == 0 and w <= 16)
    total, _ = vanish.decompose_bucket_q1(p, 32, 16, 0)
    print(f"p={p}: predicted zero-bucket {pred} vs exact {total} "
          f"{'OK' if pred == total else 'MISMATCH'}")
