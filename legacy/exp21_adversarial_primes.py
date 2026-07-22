"""
Experiment 21: manufactured adversarial primes (bucketlab-powered).

Random sweeps only STUMBLE on inflated primes. Here we construct them:
  1. sample weight-6 vectors v in {-1,0,1}^16 (half-basis of Z[zeta_32]);
  2. norm N(v) = prod over the 16 embeddings zeta -> zeta^odd  (integer <= 6^16);
  3. every prime factor p = 1 mod 32 of N(v) has v's orbit in its kernel;
  4. measure the EXACT 0-bucket at p via decompose_bucket_q1 (p-independent MitM)
     and detect multi-orbit conspiracies via the pm1 census.
Predictions (anatomy law): one wt-6 orbit => 0-bucket = 12870 + 32*252 = 20934
(+ any extra orbits); ratio vs (M0 + C(32,16)/p) ~ 1.63 for p >> 6e8.
Also HUNT: primes whose census shows >= 2 orbits at weight <= 6 -- a regime never
observed in any sweep.
"""
import numpy as np
import random
import vanish as bl
from math import comb

random.seed(23)
s, r = 32, 16
M0 = comb(16, 8)
Cs = comb(32, 16)
half = 16

zeta = np.exp(2j * np.pi / 32)


def norm_of(vec):  # vec: dict pos -> +-1
    prod = 1.0 + 0j
    for k in range(1, 32, 2):
        conj = sum(c * zeta ** (i * k) for i, c in vec)
        prod *= conj
    n = round(prod.real)
    assert abs(prod.imag) < 1e-3 and abs(prod.real - n) < 1e-3, "norm not integral?"
    return abs(n)


def pollard_rho(n):
    if n % 2 == 0:
        return 2
    while True:
        x = random.randrange(2, n)
        y, c, d = x, random.randrange(1, n), 1
        while d == 1:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = np.gcd(abs(x - y), n) if x != y else n
            d = int(d)
        if d != n:
            return d


def factorize(n):
    out = []
    for d in (2, 3, 5, 7, 11, 13):
        while n % d == 0:
            out.append(d)
            n //= d
    stack = [n] if n > 1 else []
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        if bl.is_prime(m):
            out.append(m)
        else:
            d = pollard_rho(m)
            stack += [d, m // d]
    return out


# --- 1-3: harvest adversarial primes ------------------------------------------
harvest = {}
for trial in range(400):
    pos = random.sample(range(half), 6)
    vec = tuple(sorted((i, random.choice((-1, 1))) for i in pos))
    N = norm_of(vec)
    if N == 0:
        continue
    for p in set(factorize(N)):
        if p > 32 and (p - 1) % 32 == 0:
            harvest.setdefault(p, set()).add(vec)

print(f"harvested {len(harvest)} adversarial primes = 1 mod 32 from 400 vectors")
print(f"size range: {min(harvest):,} .. {max(harvest):,}\n")

# --- 4: measure exact 0-buckets, detect multi-orbit primes ---------------------
print(f"{'p':>15} {'census w<=6 (pm1)':>18} {'0-bucket':>9} {'profile':>28} "
      f"{'ratio':>6}")
rows = []
for p in sorted(harvest):
    cen = bl.census_direct(p, s, 1, 6)          # pm1 coefficients, weight <= 6
    total, per_w = bl.decompose_bucket_q1(p, s, r, 0)
    pigeon = Cs / p
    ratio = total / (M0 + pigeon)
    prof = {w: c for w, c in enumerate(per_w) if c and w > 0}
    rows.append((ratio, p, cen, total, prof))
    flag = "  <== MULTI-ORBIT" if sum(cen[2:7]) > 32 else ""
    print(f"{p:>15,} {str(cen[2:7]):>18} {total:>9} {str(prof):>28} "
          f"{ratio:>6.3f}{flag}")

rows.sort(reverse=True)
best = rows[0]
print(f"\nworst manufactured ratio: {best[0]:.3f} at p={best[1]:,} "
      f"(sweep record was 1.594; one-orbit ceiling ~ 1 + 8064/12870 = 1.627)")
