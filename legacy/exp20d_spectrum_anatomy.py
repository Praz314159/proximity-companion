"""
Experiment 20d: spectrum anatomy at s = 32, q = 1 -- what makes tau bad?

For representative primes: compute N(lambda) by DP, spectrum C(tau) by FFT.
The spectrum is constant on mu_s-dilation cosets tau*mu_s ((p-1)/s cosets).
For the top-10 spike cosets and 10 random cosets, compute the Newton-Weil
predictor  eta_max(tau, J) := max_{j <= J} |eta(j tau)|  where
eta(c) = sum_{g in mu_s} e_p(c g)  (dilated Gauss periods = power sums of the
phase multiset). Question: do spikes coincide with tau whose LOW-j dilated
periods are large (the mechanism the pointwise proof must control), and how
strong is the correlation over the whole spectrum?
"""
import numpy as np
from math import comb
import sys

sys.path.insert(0, "/Users/prashanth/Desktop/Research/cryptography/proximity_explorations/useful_families")
from useful_families import subgroup, is_prime

s, r = 32, 16

for p in (3457, 47041, 89633, 65537):
    if not is_prime(p) or (p - 1) % s:
        continue
    G = subgroup(p, s)
    T = np.zeros((r + 1, p), dtype=np.int64)
    T[0, 0] = 1
    c = 0
    for g in G:
        c += 1
        for j in range(min(c, r), 0, -1):
            T[j] += np.roll(T[j - 1], g)
    N = T[r].astype(np.float64)
    C = np.fft.fft(N)
    mag = np.abs(C)
    mag[0] = 0

    # eta(c) for all c via FFT of the subgroup indicator
    ind = np.zeros(p)
    for g in G:
        ind[g] = 1
    eta = np.abs(np.fft.fft(ind))          # eta[c] = |sum_g e_p(-cg)| = |eta(c)|

    # dilation-coset structure: representatives = smallest tau in each coset
    seen = np.zeros(p, dtype=bool)
    reps = []
    for t0 in range(1, p):
        if not seen[t0]:
            orb = [(t0 * g) % p for g in G]
            for x in orb:
                seen[x] = True
            reps.append(t0)
    reps = np.array(reps)

    mag_r = mag[reps]
    order = np.argsort(mag_r)[::-1]
    print(f"\np = {p}: sqrt(pigeonhole*p) = {(comb(s,r)):.3e}^.5.. "
          f"spec max = {mag_r.max():.4e}, mean = {mag_r.mean():.4e}, "
          f"Weil sqrt(p) = {p**0.5:.1f}")
    print(f"  {'rank':>4} {'tau':>8} {'|C(tau)|':>11} {'eta(tau)':>9} "
          f"{'max_j<=4':>9} {'max_j<=16':>10}")
    rng = np.random.default_rng(5)
    rand_idx = rng.choice(len(reps), 10, replace=False)
    for label, idxs in (("TOP", order[:8]), ("RND", rand_idx)):
        for i in idxs:
            tau = int(reps[i])
            e1 = eta[tau]
            e4 = max(eta[(j * tau) % p] for j in range(1, 5))
            e16 = max(eta[(j * tau) % p] for j in range(1, 17))
            print(f"  {label:>4} {tau:>8} {mag_r[i]:>11.4e} {e1:>9.2f} "
                  f"{e4:>9.2f} {e16:>10.2f}")
    # global correlation over all cosets
    lo = np.array([max(eta[(j * int(t)) % p] for j in range(1, 5)) for t in reps])
    cc = np.corrcoef(np.log(mag_r + 1), lo)[0, 1]
    print(f"  corr( log|C|, max_j<=4 |eta(j tau)| ) over all "
          f"{len(reps)} cosets: {cc:.3f}")
