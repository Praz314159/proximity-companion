"""Round 7b of the graded-rigidity campaign: the crossing regime at
(32,15), from the cached record list — no cut enumeration needed
(the closure theorem builds the filtered graph from member windows).

At t = 18 = k + 3, the first crossing threshold: cross-compatibility
between members needs overlap >= 2r - t = 14 = k - 1, the MAXIMUM
possible — i.e. difference weight exactly d_min. So A_cross lives on
the round-3 minimal-difference graph restricted to Lam_18, with
complete-bipartite 6 x 6 blocks per edge (each side: the full
14-overlap plus 2 of the remaining 4 agreement points): the block
norm is exactly 6, and

    ||A_cross|| <= 6 * lambda_max(minimal-difference graph on Lam_18).

The gate: (A) the cached profile and the cap (Lam_19 empty);
(B) closed-window ladder consistency at u = 17, 18; (C) the t = 18
filtered graph: cross-edge census, TRUE ||A_cross|| vs the 6*lambda
block bound vs 6*max-degree; (D) the Weyl-corrected spectral count
vs |Lam_18| — the face's first exercise where crossing is real.
"""

GATE = {
    "labels": ["eng:crossingscale"],
    "notes": "crossing regime exercised at (32,15,18): A_cross = "
             "6x6 blocks on the minimal-difference graph of Lam_18",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_crossing_scale.py",
}

import functools
import time
from collections import Counter
from itertools import combinations
from math import comb
import numpy as np
import vanish

print = functools.partial(print, flush=True)
t0 = time.time()
checks = []
SCRATCH = ("/private/tmp/claude-501/-Users-prashanth-Dev-Research"
           "-cryptography-proximity-explorations/08b1818a-1371-4d60"
           "-ac02-f5b50b93926b/scratchpad")


def check(msg, ok):
    checks.append(ok)
    print(("  PASS  " if ok else "  FAIL  ") + msg)


p, s, k = 65537, 32, 15
r = k + 1
top = np.array([int(x) % p for x in vanish.top_word(p, s, r, 0)],
               dtype=np.int64)
w = top.copy()
w[0] = (w[0] - 4) % p
w[s // 2] = (w[s // 2] + 4) % p
lst = np.load(f"{SCRATCH}/record_list.npy").astype(np.int64)
tf = (lst == w).sum(axis=1)
prof = {int(j): int((tf == j).sum()) for j in np.unique(tf)}
print(f"cached profile by agreement: {prof}")
check(f"cap: no members beyond t = 18 (graded surplus 3)",
      max(prof) <= 18)

# (B) window-ladder consistency: closed u-windows from the profile
for u in (17, 18):
    Wu = sum(nj * comb(j, u) for j, nj in prof.items())
    print(f"  W({u}) = {Wu} (binomial transform of the profile)")
L18_idx = np.flatnonzero(tf >= 18)
L18 = len(L18_idx)
check(f"Lam_18 populated in the crossing regime: {L18} members",
      L18 >= 2)

# (C) the filtered graph at t = 18
t = 18
m = comb(t, r)                       # 153
ag18 = [frozenset(np.flatnonzero(lst[i] == w).tolist())
        for i in L18_idx]
verts = []
owner = []
for mi, A in enumerate(ag18):
    for S in combinations(sorted(A), r):
        verts.append(frozenset(S))
    owner += [mi] * comb(len(A), r)
owner = np.array(owner)
nV = len(verts)
Vm = np.zeros((nV, s), dtype=bool)
for i, S in enumerate(verts):
    Vm[i, list(S)] = True
inter = Vm.astype(np.int16) @ Vm.astype(np.int16).T
A_full = ((2 * r - inter) <= t).astype(np.float64)
np.fill_diagonal(A_full, 0)
cross = A_full * (owner[:, None] != owner[None, :])
ncross = int(cross.sum() / 2)
cnorm = float(np.linalg.eigvalsh(cross)[-1]) if ncross else 0.0
# the minimal-difference graph on Lam_18 and its block bound
prox = np.zeros((L18, L18))
for a, b in combinations(range(L18), 2):
    if len(ag18[a] & ag18[b]) >= 2 * r - t:
        prox[a, b] = prox[b, a] = 1
nprox = int(prox.sum() / 2)
lam_prox = float(np.linalg.eigvalsh(prox)[-1]) if nprox else 0.0
block_bound = 6 * lam_prox
deg_bound = 6 * float(prox.sum(axis=1).max())
print(f"  t=18 filtered graph: {nV} vertices, cross edges {ncross}; "
      f"proximity (minimal-difference) edges among Lam_18: {nprox}")
print(f"  ||A_cross|| true {cnorm:.3f} vs block bound "
      f"6*lambda(prox) = {block_bound:.3f} vs 6*maxdeg = {deg_bound:.0f}")
if ncross:
    check("block bound dominates the true cross norm",
          block_bound >= cnorm - 1e-9)
# (D) Weyl-corrected spectral count
theta = m - 1 - cnorm
ev = np.linalg.eigvalsh(A_full)
spec = int((ev >= theta - 1e-6).sum())
print(f"  spectral count {spec} at theta = {theta:.2f} vs |Lam_18| "
      f"= {L18}")
check(f"filtered spectral bound valid in the crossing regime "
      f"({spec} >= {L18})", spec >= L18)
check(f"filtered spectral bound exact or near ({spec} <= {L18 + 2})",
      spec <= L18 + 2)

print(f"\n{'ALL PASS' if all(checks) else 'FAILURES'} "
      f"({len(checks)} checks, {time.time() - t0:.0f}s)")
