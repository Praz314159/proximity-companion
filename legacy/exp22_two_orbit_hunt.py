"""
Experiment 22: the complete two-orbit hunt at s = 32, weights 4 and 6.

Completeness: a prime p = 1 mod 32 has a weight-w {+-1} kernel vector iff p
divides the cyclotomic norm of some weight-w vector. We enumerate ALL dilation
orbits at w = 4 (910 reps) and w = 6 (16,016 reps), compute ALL norms, factor
ALL of them -- so the resulting list of primes with >= 1 (resp >= 2) orbits at
these weights is exhaustive, not sampled. (Weight-2 {+-1} norms are powers of 2
-- N(1 - zeta_32^d) in 2-power cyclotomics -- so no odd prime ever has one;
verified below.)

For every prime found: exact verification (direct kernel evaluation of all
541,632 weight<=6 vectors mod p, grouped into dilation orbits), then the exact
0-bucket via the p-independent MitM decomposition, vs the anatomy-law
prediction  12870 + sum_orbits 32 * C(16 - w, (16 - w)/2).

Predictions to test:
  - single w4 orbit at large p: ratio -> (12870 + 29568)/12870 = 3.297
  - two-orbit primes: additive quanta; largest such prime = edge of the bad set.
"""
import numpy as np
import random
import vanish as bl
from math import comb, gcd
from itertools import combinations
from collections import defaultdict

random.seed(7)
s, r, half = 32, 16, 16
M0 = comb(16, 8)
Cs = comb(32, 16)
QUANTUM = {2: 32 * comb(14, 7), 4: 32 * comb(12, 6), 6: 32 * comb(10, 5)}

# --- enumerate all weight-4 and weight-6 {+-1} vectors -------------------------
def all_vectors(w):
    out = []
    for pos in combinations(range(half), w):
        for smask in range(1 << w):
            v = np.zeros(half, dtype=np.int8)
            for b, i in enumerate(pos):
                v[i] = 1 if (smask >> b) & 1 else -1
            out.append(v)
    return np.array(out)

# dilation action (mult by zeta): u[0] = -v[15], u[i] = v[i-1]
def shift(v):
    u = np.empty_like(v)
    u[:, 0] = -v[:, -1]
    u[:, 1:] = v[:, :-1]
    return u

POW3 = 3 ** np.arange(half, dtype=np.int64)
def keys(v):
    return ((v.astype(np.int64) + 1) * POW3).sum(axis=1)

def dilation_reps(V):
    best = keys(V).copy()
    cur = V.copy()
    for _ in range(31):
        cur = shift(cur)
        np.minimum(best, keys(cur), out=best)
    _, idx = np.unique(best, return_index=True)
    return V[idx], best  # representatives, canonical key per original vector

# --- norms ---------------------------------------------------------------------
zpows = np.exp(2j * np.pi * np.outer(np.arange(half), np.arange(1, 32, 2)) / 32)
def norms(V):
    # per vector: prod over 16 embeddings of sum_i v_i zeta^{i k}
    emb = V.astype(np.complex128) @ zpows          # (N, 16)
    n = np.prod(emb, axis=1).real
    return np.rint(np.abs(n)).astype(np.int64), np.abs(np.abs(n) - np.rint(np.abs(n))).max()

def pollard(n):
    if n % 2 == 0:
        return 2
    while True:
        x = random.randrange(2, n); y = x; c = random.randrange(1, n); d = 1
        while d == 1:
            x = (x * x + c) % n
            y = (y * y + c) % n; y = (y * y + c) % n
            d = gcd(abs(x - y), n) if x != y else n
        if d != n:
            return d

def factorize(n):
    out = []
    for d in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31):
        while n % d == 0:
            out.append(d); n //= d
    stack = [n] if n > 1 else []
    while stack:
        m = stack.pop()
        if m == 1: continue
        if bl.is_prime(m): out.append(m)
        else:
            d = pollard(m); stack += [d, m // d]
    return out

V4, V6 = all_vectors(4), all_vectors(6)
R4, _ = dilation_reps(V4)
R6, _ = dilation_reps(V6)
print(f"orbits: w4 = {len(R4)}, w6 = {len(R6)} "
      f"(vectors {len(V4)}, {len(V6)})")

N4, e4 = norms(R4)
N6, e6 = norms(R6)
print(f"norm integrality residual: {max(e4, e6):.2e}; "
      f"max norms: w4 {N4.max():,}, w6 {N6.max():,}")

# weight-2 sanity: all norms powers of two
V2 = all_vectors(2); R2, _ = dilation_reps(V2)
N2, _ = norms(R2)
assert all((n & (n - 1)) == 0 for n in N2), "w2 norm not a power of 2?!"
print(f"w2 check: all {len(R2)} orbit norms are powers of 2 -> no odd prime "
      f"ever has a weight-2 pm1 kernel vector (proved by exhaustion)")

prime_orbits = defaultdict(set)   # p -> set of (w, rep_index)
for w, N in ((4, N4), (6, N6)):
    for i, n in enumerate(N):
        for p in set(factorize(int(n))):
            if p > 32 and (p - 1) % 32 == 0:
                prime_orbits[p].add((w, i))
print(f"{len(prime_orbits)} primes = 1 mod 32 divide some w4/w6 norm "
      f"(exhaustive bad set for weights <= 6)")

# --- exact verification + measurement -------------------------------------------
ALL = np.vstack([V4, V6])
WTS = np.array([4] * len(V4) + [6] * len(V6))

def kernel_orbits(p):
    G = bl.subgroup(p, 32)
    pw = np.array([pow(G[1], i, p) for i in range(half)], dtype=np.int64)
    vals = (ALL.astype(np.int64) @ pw) % p
    hit = np.where(vals == 0)[0]
    if len(hit) == 0:
        return {}
    Vh = ALL[hit]
    best = keys(Vh).copy(); cur = Vh.copy()
    for _ in range(31):
        cur = shift(cur)
        np.minimum(best, keys(cur), out=best)
    orbs = defaultdict(int)
    seen = {}
    for k, w in zip(best, WTS[hit]):
        if k not in seen:
            seen[k] = w
    for k, w in seen.items():
        orbs[w] += 1
    return dict(orbs)

multi, singles_w4 = [], []
for p in sorted(prime_orbits):
    orbs = kernel_orbits(p)
    norb = sum(orbs.values())
    if norb >= 2:
        multi.append((p, orbs))
    elif orbs.get(4, 0) == 1 and p > 10 * Cs / M0:   # w4 single, structural regime
        singles_w4.append((p, orbs))

def measure(p, orbs):
    total, per_w = bl.decompose_bucket_q1(p, 32, 16, 0)
    pigeon = Cs / p
    ratio = total / (M0 + pigeon)
    pred = M0 + sum(cnt * QUANTUM[w] for w, cnt in orbs.items())
    return total, per_w, ratio, pred

print(f"\n=== primes with >= 2 dilation orbits at weight <= 6 "
      f"({len(multi)} total; COMPLETE list, p > 32, p = 1 mod 32) ===")
for p, orbs in multi:
    total, per_w, ratio, pred = measure(p, orbs)
    prof = {w: c for w, c in enumerate(per_w) if c}
    print(f"  p={p:>13,} orbits={orbs}  0-bucket={total} "
          f"(law prediction >= {pred})  ratio={ratio:.3f}  profile={prof}")

print(f"\n=== single weight-4-orbit primes in the structural regime "
      f"(predicted ratio -> 3.297) ===")
for p, orbs in sorted(singles_w4)[-12:]:
    total, per_w, ratio, pred = measure(p, orbs)
    print(f"  p={p:>13,} orbits={orbs}  0-bucket={total} (pred >= {pred})  "
          f"ratio={ratio:.3f}")

best_p, best_ratio = 0, 0.0
for p, orbs in multi + singles_w4:
    _, _, ratio, _ = measure(p, orbs)
    if ratio > best_ratio:
        best_ratio, best_p = ratio, p
print(f"\nWORST MEASURED q=1 RATIO EVER: {best_ratio:.3f} at p={best_p:,} "
      f"(previous record 1.594)")
print(f"largest two-orbit prime (edge of the weight<=6 bad set): "
      f"{max((p for p, _ in multi), default=0):,}")
