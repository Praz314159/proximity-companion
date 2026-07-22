"""
Experiment 18: verify the general-q flat-spectrum theorem at q = 2.

Theorem (to verify): for G = mu_s <= F_p^*, r < s, q < p, and (tau_1..tau_q) != 0:
   |C_r(tau)| = | sum_{|S|=r} e_p(tau_1 e_1(S) + ... + tau_q e_q(S)) |
             <= binom(r + ceil(q sqrt(p)), r),
hence every joint bucket satisfies |N(lambda) - C(s,r)/p^q| <= binom(r+ceil(q sqrt p), r).

Check at s = 32, r = 16, q = 2, several primes:
  - exact joint distribution N(l1, l2) by DP over (count, e1, e2) -- e2 updated via
    DP on vanishing-poly coefficients: adding element g maps (e1, e2) -> (e1+g, e2+g*e1).
  - max/min bucket vs pigeonhole C(32,16)/p^2 and the theorem's error term.
  - spectral check: max_{tau != (0,0)} |C(tau)| via 2D FFT vs bound.
Also report the q=2 'conjecture ratio' maxN / (M_struct(32,16,2) + pigeonhole),
M_struct = C(8,4) = 70 (ladder, t=2).
"""
import numpy as np
from math import comb, isqrt, ceil
import sys

sys.path.insert(0, "/Users/prashanth/Desktop/Research/cryptography/proximity_explorations/useful_families")
from useful_families import subgroup, is_prime

s, r, q = 32, 16, 2

for p in (97, 193, 257, 353, 449):
    if not is_prime(p) or (p - 1) % s:
        continue
    G = subgroup(p, s)
    # T[j] is a p x p int64 array over (e1, e2); adding element g:
    #   e1' = e1 + g ; e2' = e2 + g * e1   (elementary symmetric DP)
    T = [np.zeros((p, p), dtype=np.int64) for _ in range(r + 1)]
    T[0][0, 0] = 1
    # precompute row-permutation for e2 += g*e1: new[e1+g, e2+g*e1] += old[e1, e2]
    idx = np.arange(p)
    cnt = 0
    for g in G:
        cnt += 1
        for j in range(min(cnt, r), 0, -1):
            src = T[j - 1]
            # build shifted array: dest[(e1+g) % p, (e2 + g*e1) % p] += src[e1, e2]
            dest = np.zeros_like(src)
            rows = (idx + g) % p
            for e1 in range(p):
                dest[rows[e1]] += np.roll(src[e1], (g * e1) % p)
            T[j] += dest
    N = T[r]
    assert int(N.sum()) == comb(s, r)
    pigeon = comb(s, r) / p ** 2
    B = ceil(q * isqrt(p) + q)          # ceil(q*sqrt(p)) with integer slack
    err = comb(r + B, r)
    maxN, minN = int(N.max()), int(N.min())
    dev = max(maxN - pigeon, pigeon - minN)
    # spectrum
    C = np.abs(np.fft.fft2(N.astype(np.float64)))
    C[0, 0] = 0
    specmax = float(C.max())
    Mstruct = comb(8, 4)
    print(f"p={p:>4}: pigeon={pigeon:>10.2f} maxN={maxN:>7} minN={minN:>5} "
          f"maxdev={dev:>9.2f} errbd={err:.3e} dev_ok={dev <= err} | "
          f"specmax={specmax:.4e} bd={err:.3e} flat_ok={specmax <= err} | "
          f"conjratio={maxN / (Mstruct + pigeon):.3f}")
