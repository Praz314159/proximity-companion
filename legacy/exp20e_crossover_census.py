"""
Experiment 20e: mechanistic probe of the s = 64 crossover (p* ~ 3.05e9), where
direct DP is infeasible, via the exp20a-validated anatomy law:

  predicted max bucket (0-coset) = M0 + sum_w census_w^{(pm1, even)} * C(32-w, (32-w)/2)

where census_w = # weight-w vectors v in {-1,0,1}^32 (even w) with v(w) = 0 mod p.
(At s = 32 this law reproduced the measured max bucket EXACTLY at 10/10 primes.)

For ~12 primes p = 1 mod 64 near p*: enumerate census for w = 2, 4, 6 (numpy,
chunked); w = 8 spot-check on 3 primes. Report predicted conjecture ratio
(M0 + inflation + pigeon)/(M0 + pigeon), plus Poisson calibration
E[census_w] = C(32,w) 2^w / p.
"""
import numpy as np
from math import comb
from itertools import combinations
import sys

sys.path.insert(0, "/Users/prashanth/Desktop/Research/cryptography/proximity_explorations/useful_families")
from useful_families import is_prime, find_generator

s = 64
half, r = 32, 32
M0 = comb(32, 16)
Cs = comb(64, 32)
pstar = Cs // M0

# primes = 1 mod 64 near p*
primes = []
p = pstar - (pstar - 1) % 64
while len(primes) < 12:
    p += 64
    if is_prime(p):
        primes.append(p)

sign_pats = {w: np.array(np.meshgrid(*[(-1, 1)] * w, indexing="ij")).reshape(w, -1).T
             for w in (2, 4, 6, 8)}

def census(p, wlist):
    g = find_generator(p)
    w0 = pow(g, (p - 1) // s, p)
    pows = np.array([pow(w0, i, p) for i in range(half)], dtype=np.int64)
    out = {}
    for w in wlist:
        signs = sign_pats[w].astype(np.int64)          # (2^w, w)
        combos = np.array(list(combinations(range(half), w)), dtype=np.int64)
        cnt = 0
        B = max(1, 20_000_000 // (signs.shape[0] * w))
        for i in range(0, combos.shape[0], B):
            pw = pows[combos[i:i + B]]                  # (b, w)
            # vals: (b, 2^w) -- use python-object safe int64 mod (values < p*w*2 < 2^63)
            vals = (pw @ signs.T) % p
            cnt += int((vals == 0).sum())
        out[w] = cnt
    return out

print(f"s=64: M0={M0:.4e}, C(s,r)={Cs:.4e}, crossover p*={pstar}")
print(f"quantum per weight-w orbit (64 vectors): w=2: {64*comb(30,15)/M0:.3f} M0, "
      f"w=4: {64*comb(28,14)/M0:.3f} M0, w=6: {64*comb(26,13)/M0:.3f} M0, "
      f"w=8: {64*comb(24,12)/M0:.3f} M0")
print(f"E[census_w] at p*: " + ", ".join(
    f"w={w}: {comb(32,w)*2**w/pstar:.2e}" for w in (2, 4, 6, 8)))
print(f"\n{'p':>12} {'c2':>3} {'c4':>3} {'c6':>4} {'c8':>5} {'inflation/M0':>13} "
      f"{'pred ratio':>10}")
for i, p in enumerate(primes):
    wl = (2, 4, 6, 8) if i < 3 else (2, 4, 6)
    c = census(p, wl)
    infl = sum(c.get(w, 0) * comb(32 - w, (32 - w) // 2) for w in (2, 4, 6, 8))
    pig = Cs / p
    ratio = (M0 + infl + pig) / (M0 + pig)
    c8 = str(c.get(8, "-"))
    print(f"{p:>12} {c[2]:>3} {c[4]:>3} {c[6]:>4} {c8:>5} {infl / M0:>13.4f} "
          f"{ratio:>10.4f}", flush=True)
