"""Stage 28 (E3) — dissect the p = 77569 tail event at s = 32.

Enumerate all C(32,16) subsets (numpy, chunked unrank), find those with
e_1(S) = 0 mod 77569, reduce to dilation orbits, and split them into
structural (sum zero in Z[zeta_32], i.e. antipodal) vs accidental. For
the accidental orbits compute exact values in Z[zeta_32] and their
associate classes: the pre-registered hypothesis (from the E2a
overdispersion finding) is that the 2.3x excess over the volume envelope
is carried by FEW high-multiplicity value classes dying together, not by
many independent values.
"""
import json
import time
from collections import Counter
from itertools import combinations
from math import comb

import numpy as np
import vanish

import sys as _s, os as _o
_s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..', 'census'))
from census_norms_exact import cyclotomic, reduce_mod_phi, canon, norm, factorize  # noqa: E402

P, S, R = 77569, 32, 16
dom = np.array(vanish.subgroup(P, S), dtype=np.int64)

T = np.zeros((S + 1, R + 1), dtype=np.int64)
T[:, 0] = 1
for n in range(1, S + 1):
    for k in range(1, min(n, R) + 1):
        T[n][k] = T[n - 1][k - 1] + T[n - 1][k]

def unrank_block(ranks):
    B = ranks.shape[0]
    Rm = ranks.copy()
    need = np.full(B, R, dtype=np.int64)
    out = np.zeros((B, R), dtype=np.int64)
    for pos in range(S):
        cnt = T[S - pos - 1, np.maximum(need - 1, 0)]
        take = (need > 0) & (Rm < cnt)
        rows = np.where(take)[0]
        out[rows, (R - need)[rows]] = pos
        Rm = np.where((need > 0) & ~take, Rm - cnt, Rm)
        need = need - take.astype(np.int64)
    return out

total = comb(S, R)
chunk = 1 << 22
hits = []
t0 = time.time()
for lo in range(0, total, chunk):
    hi = min(lo + chunk, total)
    idx = unrank_block(np.arange(lo, hi, dtype=np.int64))
    sums = dom[idx].sum(axis=1) % P
    for row in np.where(sums == 0)[0]:
        hits.append(tuple(int(x) for x in idx[row]))
    if lo // chunk % 30 == 0:
        print(f"  {100*hi/total:5.1f}%  hits so far {len(hits)} "
              f"({time.time()-t0:.0f}s)", flush=True)
print(f"total zero-sum subsets at p={P}: {len(hits)}", flush=True)

# orbits and structural split (structural <=> antipodal: exponent set
# closed under +16 mod 32)
orbits = {}
for Sset in hits:
    rep = min(tuple(sorted((x + d) % S for x in Sset)) for d in range(S))
    orbits.setdefault(rep, 0)
    orbits[rep] += 1
struct = [o for o in orbits if all(((x + 16) % S) in o for x in o)]
acc = [o for o in orbits if o not in struct]
print(f"orbits: {len(orbits)} total, {len(struct)} structural (antipodal), "
      f"{len(acc)} accidental (envelope predicts ~242)", flush=True)

# exact values of the accidental orbits
phi = cyclotomic(S)
classes = Counter()
norms = {}
for o in acc:
    vec = [0] * S
    for x in o:
        vec[x] += 1
    v = tuple(reduce_mod_phi(vec, phi))
    c = canon(v, S, phi)
    classes[c] += 1
    if c not in norms:
        norms[c] = norm(list(v), phi)
mult = Counter(classes.values())
print(f"accidental orbits fall into {len(classes)} associate classes; "
      f"multiplicity profile {dict(sorted(mult.items()))}", flush=True)
top = classes.most_common(5)
for c, m in top:
    n = norms[c]
    f = factorize(n)
    print(f"  class x{m}: |N| = {n:.3e}, factors {dict(f)}", flush=True)
json.dump({"p": P, "hits": len(hits), "orbits": len(orbits),
           "structural": len(struct), "accidental": len(acc),
           "classes": len(classes),
           "mult_profile": {str(k): v for k, v in sorted(mult.items())}},
          open("probe_77569_clump.json", "w"))
print("written", flush=True)
