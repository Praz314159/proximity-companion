"""
Experiment 22b: the exact all-primes threshold for s = 32.

Compute max |N(v)| over ALL 3^16 - 1 nonzero {-1,0,1}^16 vectors (per weight).
Consequence (theorem by exhaustion + anatomy law + Theorem B): for every prime
p = 1 mod 32 with p > max-norm, the pm1 kernel is EMPTY at every weight, hence
the 0-bucket equals C(16,8) = 12870 exactly, hence the C.6/rung word's list is
exactly structural -- for ALL such p, no exceptional set, no 'almost all'.
Also outputs the per-weight norm maxima N_max(w): a weight-w orbit can only
exist at primes p <= N_max(w) -- the anticorrelation law's quantitative form.
"""
import numpy as np

half = 16
zp = np.exp(2j * np.pi * np.outer(np.arange(half), np.arange(1, 32, 2)) / 32)

CH = 1 << 20
total = 3 ** half
maxn = np.zeros(half + 1)
p3 = 3 ** np.arange(half, dtype=np.int64)
for start in range(0, total, CH):
    idx = np.arange(start, min(start + CH, total), dtype=np.int64)
    digits = (idx[:, None] // p3[None, :]) % 3 - 1        # (chunk, 16) in {-1,0,1}
    w = np.abs(digits).sum(axis=1)
    emb = digits.astype(np.complex128) @ zp               # (chunk, 16)
    nrm = np.abs(np.prod(emb, axis=1))
    for wt in range(1, half + 1):
        m = w == wt
        if m.any():
            maxn[wt] = max(maxn[wt], nrm[m].max())

print("per-weight maximum norms N_max(w) (a weight-w pm1 orbit can only exist "
      "at p <= N_max(w)):")
crossover = 601080390 / 12870
for wt in range(1, half + 1):
    reg = "pigeonhole-only" if maxn[wt] < crossover else "reaches structural regime"
    print(f"  w={wt:>2}: N_max = {maxn[wt]:>16,.0f}   [{reg}]")
print(f"\ncrossover p* = C(32,16)/M0 = {crossover:,.0f}")
print(f"GLOBAL THRESHOLD P* = {maxn.max():,.0f}:")
print(f"  for every prime p = 1 mod 32 with p > P*, the pm1 kernel is empty at "
      f"every weight,\n  so the 0-bucket = 12870 exactly and the rung word's "
      f"list is exactly structural -- ALL p, unconditionally.")
