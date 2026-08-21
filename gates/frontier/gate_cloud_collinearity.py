"""Gate: the cloud collinearity lemma at (16,7).

Round 3c reduced the last case of triple general position to a
nondegeneracy of the moment cloud: dim D >= 2 forces the three
complements' cloud points e(comp A_i) onto an affine line. Collinear
triples DO exist in the cloud — a common 6-core Z gives the pencil
E_{Z u {x}} = E_Z + x zE_Z, a line through 10 points — but pencil
triples have pairwise intersections of size 6, while codeword triples
force |comp_i n comp_j| = s − |A_i u A_j| <= 4 (Bezout). The lemma
with teeth: NO affinely collinear triple of 7-subset cloud points has
all three pairwise intersections <= 4.

Method: canonical line signatures over all C(11440, 2) pairs
(normalized direction + normalized base point, 61-bit hashed), sort,
group; every >= 3-point line is exactly verified and its point
triples classified by pairwise intersection size. PASS iff every
collinear triple has some pairwise intersection >= 5.
"""

GATE = {
    "labels": ["splice:cloud-collinearity"],
    "notes": "cloud collinearity lemma at (16,7): over all C(11440,2) "
             "pairs of 7-subset cloud points, every affinely collinear "
             "triple has some pairwise intersection >= 5, so no Bezout- "
             "compatible collinear codeword triple exists",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish.subgroup"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_cloud_collinearity.py",
}

import itertools
import numpy as np
import vanish

p, s, tsub = 65537, 16, 7                  # cloud level: 7-subsets
dom = vanish.subgroup(p, s)

subs = list(itertools.combinations(range(s), tsub))
N = len(subs)
print(f"cloud: {N} points at level {tsub}")

# e-vectors: coefficients of prod (1 + x z), coords e_1..e_7 (e_0 = 1)
pts = np.zeros((N, tsub), dtype=np.int64)
for i, T in enumerate(subs):
    c = [1]
    for ix in T:
        x = dom[ix]
        c = [(c[j] if j < len(c) else 0) + (x * c[j-1] if j >= 1 else 0)
             for j in range(len(c) + 1)]
        c = [v % p for v in c]
    pts[i] = c[1:]

inv = np.zeros(p, dtype=np.int64)
inv[1] = 1
for a in range(2, p):
    inv[a] = (-(p // a) * inv[p % a]) % p

rng = np.random.default_rng(20260805)
M = (1 << 61) - 1
R = rng.integers(1, M, size=2 * tsub + 1, dtype=np.int64)

keys, iis, jjs = [], [], []
for i in range(N - 1):
    d = (pts[i+1:] - pts[i]) % p                       # (n, 7)
    n = d.shape[0]
    lead = (d != 0).argmax(axis=1)
    lv = d[np.arange(n), lead]
    dn = d * inv[lv][:, None] % p                      # normalized direction
    base = (pts[i] - pts[i][lead][:, None] * dn) % p   # zero the lead coord
    h = (R[0] * lead) % M
    for c in range(tsub):
        h = (h + R[1+c] * dn[:, c] + R[1+tsub+c] * base[:, c]) % M
    keys.append(h)
    iis.append(np.full(n, i, dtype=np.int32))
    jjs.append(np.arange(i+1, N, dtype=np.int32))
keys = np.concatenate(keys)
iis = np.concatenate(iis)
jjs = np.concatenate(jjs)
order = np.argsort(keys, kind="stable")
keys, iis, jjs = keys[order], iis[order], jjs[order]
print(f"{len(keys):,} pairs hashed and sorted")

# group duplicate keys -> candidate lines with >= 3 points
starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
ends = np.r_[starts[1:], len(keys)]
masks = [sum(1 << ix for ix in T) for T in subs]

def collinear(a, b, c):
    """exact affine collinearity of three cloud points"""
    d1 = (pts[b] - pts[a]) % p
    d2 = (pts[c] - pts[a]) % p
    nz = np.flatnonzero(d1)
    if len(nz) == 0:
        return True
    lam = d2[nz[0]] * inv[d1[nz[0]]] % p
    return bool(np.all((d2 - lam * d1) % p == 0))

lines = 0
pencil_triples = 0
bezout_violations = []
inter_hist = {}
for st, en in zip(starts, ends):
    if en - st < 3:                        # < 3 pairs cannot be 3 points
        continue
    members = sorted(set(iis[st:en]) | set(jjs[st:en]))
    # exact verification (hash-collision guard): keep the maximal
    # exactly-collinear subset through the first two members
    a, b = members[0], members[1]
    on_line = [m for m in members if m in (a, b) or collinear(a, b, m)]
    if len(on_line) < 3:
        continue
    lines += 1
    for T3 in itertools.combinations(on_line, 3):
        ints = sorted(bin(masks[x] & masks[y]).count("1")
                      for x, y in itertools.combinations(T3, 2))
        key = tuple(ints)
        inter_hist[key] = inter_hist.get(key, 0) + 1
        pencil_triples += 1
        if ints[-1] <= 4:                  # all pairwise <= 4: Bezout-live
            bezout_violations.append((T3, ints))

print(f"lines with >= 3 cloud points: {lines}")
print(f"collinear triples: {pencil_triples}")
print("pairwise-intersection patterns:",
      dict(sorted(inter_hist.items())))
print(f"Bezout-compatible collinear triples (all pairwise <= 4): "
      f"{len(bezout_violations)}")
for T3, ints in bezout_violations[:5]:
    print("  VIOLATION:", [sorted(subs[x]) for x in T3], ints)
# VERDICT (2026-08-06): the lemma is REFUTED — 2,528 Bezout-
# compatible collinear triples exist, all core-promoted from
# disjoint-support seeds: 64 level-3 seeds (x C(7,4)=35 cores =
# 2,240 at pattern (4,4,4)) and 72 level-4 seeds (x C(4,3)=4 =
# 288 at (3,3,3)). The 64 seeds fall in 4 dilation orbits with
# class-coordinate (top-e) difference patterns (4,6,6), (2,4,10),
# (2,2,12) — multiplicative-class stratified. These are exactly
# potential u3 = 12 list-triples; neither measured heavy list
# contains one. The refutation redirects the rigidity program: see
# WINDOWED-RECURRENCE round 3d.
print(f"\nVERDICT: lemma REFUTED with structure — "
      f"{len(bezout_violations)} Bezout-compatible collinear triples, "
      f"core-promoted from disjoint seeds (see header)")
