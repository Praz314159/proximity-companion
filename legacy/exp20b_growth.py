"""
Experiment 20b: growth of the worst-case conjecture ratio in s (falsification axis).

conjratio(p) := max_lambda N(lambda) / (M_struct + C(s,r)/p),  r = s/2, q = 1.
Sweep s = 64 (exact int64 DP, all p = 1 mod 64 up to 300k) and s = 128 (float64 DP,
p up to 200k sampled). If worst-case ratio grows like 2^{cs}, the bucket conjecture
is dead; if ~poly(s), strong support. Also record, per prime, the size of the
low-weight kernel census (weight <= 4, coefficients in [-2,2]) to correlate
mechanism with ratio.
"""
import numpy as np
from math import comb
from itertools import combinations
import sys

sys.path.insert(0, "/Users/prashanth/Desktop/Research/cryptography/proximity_explorations/useful_families")
from useful_families import subgroup, is_prime


def bucket_max(p, s, r, dtype):
    G = subgroup(p, s)
    T = np.zeros((r + 1, p), dtype=dtype)
    T[0, 0] = 1
    c = 0
    for g in G:
        c += 1
        for j in range(min(c, r), 0, -1):
            T[j] += np.roll(T[j - 1], g)
    return T[r].max(), T[r]


def low_weight_census(p, s, wmax=4):
    """# nonzero kernel vectors with coefficients in [-2,2], weight <= wmax."""
    half = s // 2
    w = subgroup(p, s)[1]
    pows = [pow(w, i, p) for i in range(half)]
    cnt = 0
    from itertools import combinations as C2, product
    for wt in range(2, wmax + 1):
        for pos in C2(range(half), wt):
            for coefs in product((-2, -1, 1, 2), repeat=wt):
                if sum(c * pows[i] for c, i in zip(coefs, pos)) % p == 0:
                    cnt += 1
    return cnt


for s, pmax, dtype, census_wmax in ((64, 300000, np.int64, 3),
                                    (128, 200000, np.float64, 0)):
    r = s // 2
    M0 = comb(s // 2, r // 2)
    Cs = comb(s, r)
    print(f"=== s={s}, r={r}: M0={M0:.3e}, C(s,r)={Cs:.3e}, "
          f"crossover p* ~ {Cs / M0:.3e} ===", flush=True)
    ps = [p for p in range(s + 1, pmax, s) if is_prime(p)]
    if s == 128:
        ps = ps[::3]
    results = []
    for p in ps:
        mx, _ = bucket_max(p, s, r, dtype)
        ratio = float(mx) / (M0 + Cs / p)
        cen = low_weight_census(p, s, census_wmax) if census_wmax else -1
        results.append((ratio, p, float(mx), cen))
    results.sort(reverse=True)
    print(f"  primes tested: {len(ps)}; WORST 10 ratios:")
    print(f"  {'p':>8} {'ratio':>7} {'maxN':>13} {'lowwt_census':>12}")
    for ratio, p, mx, cen in results[:10]:
        print(f"  {p:>8} {ratio:>7.3f} {mx:>13.4e} {cen:>12}")
    med = sorted(x[0] for x in results)[len(results) // 2]
    print(f"  median ratio: {med:.3f}; worst: {results[0][0]:.3f} at p={results[0][1]}",
          flush=True)
