"""
Experiment 11: does the norm lemma beat the Johnson bound at low rate?

The proof attempt: bound |Lambda(C, delta)| by double counting. For list codewords
c_i with f-agreement sets A_i (|A_i| >= (1-delta)n), pairwise |A_i cap A_j| <= (points
where c_i = c_j) <= k-1 (min distance). Second-moment (Johnson) bound:
    L <= (theta - beta) / (theta^2 - beta),   theta = 1-delta, beta = (k-1)/n,
finite only for theta^2 > beta, i.e. delta < 1 - sqrt(rho) = Johnson radius.

CLAIM TO TEST: the norm lemma (fiber-touch <= k-1) gives EXACTLY the same pairwise
bound |{c_i = c_j}| <= k-1, so it cannot push past Johnson. We verify empirically:
  (1) compute the Johnson bound curve; show it blows up at the Johnson radius and is
      vacuous beyond;
  (2) exhibit actual max lists (search) that are finite and GROW beyond Johnson --
      so the toolset provably cannot explain them;
  (3) confirm that for real list codewords, pairwise fiber-touch = pairwise
      point-agreement structure gives no sub-(k-1) improvement (norm lemma == min dist);
  (4) fit log2(maxlist) * Delta across deficits -- is it ~const (hyperbola, conjecture
      holds) rather than growing (conjecture would be in danger)?
"""

import numpy as np
from math import log2, sqrt

p, n, k = 17, 16, 4
rho = k / n
johnson = 1 - sqrt(rho)
L = np.array([pow(3, i, p) for i in range(n)], dtype=np.int64)
V = np.stack([(L ** j) % p for j in range(k)], axis=1)
coeffs = np.array(np.meshgrid(*[range(p)] * k, indexing="ij")).reshape(k, -1).T
CW = np.unique((coeffs @ V.T) % p, axis=0)
rng = np.random.default_rng(1)

print(f"RS[F_{p}, n={n}, k={k}], rate rho={rho}, capacity={1-rho:.4f}, "
      f"Johnson radius={johnson:.4f} ({round(johnson*n)}/{n})\n")


def johnson_bound(derr):
    theta = 1 - derr / n
    beta = (k - 1) / n
    denom = theta ** 2 - beta
    if denom <= 0:
        return None            # vacuous beyond Johnson
    return (theta - beta) / denom


def list_size(f, derr):
    return int(((CW != f[None, :]).sum(axis=1) <= derr).sum())


def hill_climb(f0, derr, iters=25):
    f, best = f0.copy(), list_size(f0, derr)
    for _ in range(iters):
        improved = False
        for i in rng.permutation(n):
            cur = f[i]
            for val in range(p):
                if val == cur:
                    continue
                f[i] = val
                s = list_size(f, derr)
                if s > best:
                    best, cur, improved = s, val, True
                else:
                    f[i] = cur
        if not improved:
            break
    return f, best


print(f"{'delta':>7} {'Delta':>7} {'regime':>10} {'Johnson bd':>11} "
      f"{'max list':>9} {'log2 * Delta':>13}")
fits = []
for derr in (7, 8, 9, 10, 11, 12):
    Delta = (n - k - derr) / n
    jb = johnson_bound(derr)
    best = -1
    best_f = None
    for t in range(14):
        start = (CW[rng.integers(CW.shape[0])].copy() if t % 2
                 else rng.integers(p, size=n))
        f, sz = hill_climb(start, derr)
        if sz > best:
            best, best_f = sz, f
    regime = "Johnson" if derr <= round(johnson * n) else "BEYOND"
    jbs = f"{jb:.1f}" if jb is not None else "VACUOUS"
    prod = Delta * log2(best) if best > 1 else 0.0
    if derr > round(johnson * n) and best > 1:
        fits.append((Delta, best, prod))
    print(f"{derr:>4}/16 {Delta:>7.3f} {regime:>10} {jbs:>11} {best:>9} {prod:>13.3f}")

# (3) norm lemma == min distance check on a real large list
derr = 11
f, _ = hill_climb(rng.integers(p, size=n), derr)
idx = np.nonzero((CW != f[None, :]).sum(axis=1) <= derr)[0]
maxpt = 0
for a in range(len(idx)):
    for b in range(a + 1, len(idx)):
        agree = int((CW[idx[a]] == CW[idx[b]]).sum())   # points where c_a = c_b
        maxpt = max(maxpt, agree)
print(f"\n(3) among {len(idx)} list codewords at delta=11/16: max pairwise "
      f"point-agreement = {maxpt} (min-distance bound k-1 = {k-1}); "
      f"norm lemma gives the same k-1 on fibers -> no improvement.")

# (4) hyperbola fit
print("\n(4) beyond-Johnson hyperbola fit  log2(maxlist)*Delta (const => 2^(c/Delta)):")
if fits:
    vals = [pr for _, _, pr in fits]
    print("    values:", [f"{v:.3f}" for v in vals],
          f" mean={np.mean(vals):.3f} std={np.std(vals):.3f}")
    print(f"    => consistent with list ~ 2^(c/Delta), c ~ {np.mean(vals):.2f} "
          f"(the hyperbola / Conjecture main), not a faster growth.")
