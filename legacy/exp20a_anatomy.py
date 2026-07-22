"""
Experiment 20a: mechanistic anatomy of the q=1 landscape at s=32.

For each prime (worst-ratio primes from exp17 + typical + special):
  1. DP -> full N(lambda), maxN, argmax lambda*.
  2. EXACT decomposition of the max bucket: enumerate all eps in {-1,0,1}^16 with
     sum eps_i w^i = lambda* (mod p) by meet-in-the-middle (3^8 per side); the
     bucket must equal sum of class sizes C(z, (16-wt)/2) -- verify EXACTLY.
  3. Kernel census: all nonzero v in [-2,2]^16 with v(w) = 0 (5^8 per side MitM);
     report count, weight profile, parity split (odd-weight vectors cannot merge
     even-r classes).
Output: per prime, the anatomy line; then correlation summary of ratio vs census.
"""
import numpy as np
from math import comb
from itertools import product
import sys
from collections import Counter

sys.path.insert(0, "/Users/prashanth/Desktop/Research/cryptography/proximity_explorations/useful_families")
from useful_families import subgroup, is_prime

s, r = 32, 16
half = 16
M0 = comb(16, 8)
Cs = comb(s, r)


def dp_dist(p):
    G = subgroup(p, s)
    T = np.zeros((r + 1, p), dtype=np.int64)
    T[0, 0] = 1
    c = 0
    for g in G:
        c += 1
        for j in range(min(c, r), 0, -1):
            T[j] += np.roll(T[j - 1], g)
    return T[r], G


def class_size(eps):
    wt = sum(1 for e in eps if e)
    z = half - wt
    if (r - wt) % 2 or (r - wt) // 2 > z or wt > r:
        return 0
    return comb(z, (r - wt) // 2)


def side_table(pows, rng):
    """value -> list of eps-tuples over given coordinate range, eps in {-1,0,1}."""
    tab = {}
    n = len(rng)
    for coefs in product((-1, 0, 1), repeat=n):
        v = sum(c * pows[i] for c, i in zip(coefs, rng)) % p
        tab.setdefault(v, []).append(coefs)
    return tab


def census_table(pows, rng):
    tab = {}
    n = len(rng)
    for coefs in product((-2, -1, 0, 1, 2), repeat=n):
        v = sum(c * pows[i] for c, i in zip(coefs, rng)) % p
        tab.setdefault(v, []).append(coefs)
    return tab


PRIMES = [3457, 26113, 47041, 65537, 77569, 89633, 92641, 127297, 178561, 180001]
rows = []
for p in PRIMES:
    if not is_prime(p) or (p - 1) % s:
        continue
    N, G = dp_dist(p)
    maxN = int(N.max())
    lam = int(N.argmax())
    w = G[1]
    pows = [pow(w, i, p) for i in range(half)]

    # (2) decompose max bucket
    A = side_table(pows, range(8))
    classes = []
    for coefs in product((-1, 0, 1), repeat=8):
        vB = sum(c * pows[i + 8] for c, i in zip(coefs, range(8))) % p
        need = (lam - vB) % p
        for ca in A.get(need, []):
            eps = ca + coefs
            cs_ = class_size(eps)
            if cs_:
                classes.append((sum(1 for e in eps if e), cs_))
    total = sum(c for _, c in classes)
    wt_prof = Counter(wt for wt, _ in classes)
    # (3) kernel census
    CA = census_table(pows, range(8))
    census_w = Counter()
    for coefs in product((-2, -1, 0, 1, 2), repeat=8):
        vB = sum(c * pows[i + 8] for c, i in zip(coefs, range(8))) % p
        for ca in CA.get((-vB) % p, []):
            v = ca + coefs
            wt = sum(1 for e in v if e)
            if wt:
                census_w[wt] += 1
    ncen = sum(census_w.values())
    even_cen = sum(v for k, v in census_w.items() if k % 2 == 0)
    ratio = maxN / (M0 + Cs / p)
    rows.append((p, ratio, maxN, total, len(classes), dict(sorted(wt_prof.items())),
                 ncen, even_cen, dict(sorted(census_w.items()))))
    print(f"p={p:>7}: ratio={ratio:5.3f} maxN={maxN:>6} decomp_sum={total:>6} "
          f"{'EXACT' if total == maxN else 'MISMATCH!'} "
          f"#classes={len(classes):>3} class_wts={dict(sorted(wt_prof.items()))}",
          flush=True)
    print(f"          census: {ncen} vectors (even-wt {even_cen}), "
          f"by weight {dict(sorted(census_w.items()))}", flush=True)

print("\nsummary: ratio vs even-weight census")
for p, ratio, maxN, *_ , ncen, even_cen, cw in rows:
    print(f"  p={p:>7} ratio={ratio:5.3f} even_census={even_cen:>6} total={ncen:>7}")
