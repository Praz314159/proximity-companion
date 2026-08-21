"""Gate: excess monotonicity of the collinearity locus at (16,7).

Round 4 proved two lemmas: F (any nondegenerate collinear cloud
triple factors over its triple core with pairwise-DISJOINT residuals,
collinearity descending) and S (on Lam_t members, every residual has
size >= e + 1 = t - k + 1). At t = 10 (e = 3, cloud level 6) they
predict: (i) every collinear triple has all three pairwise
intersections EQUAL (= the triple core, F); (ii) Bezout-compatible
triples (all pairwise |B_i n B_j| <= 2, i.e. |A_i n A_j| <= k - 1)
have residual size sigma = 6 - |core| >= 4 = e + 1, so the level-3
seeds of the t = 9 locus MUST be absent from the codeword-compatible
locus here, with minimal sigma exactly 4 (the classified level-4
seeds reappearing over smaller cores). Novel sigma = 5, 6 seeds are
a finding either way (route (a): is the seed list bounded?).
"""

GATE = {
    "labels": ["splice:excess-monotonicity"],
    "notes": "excess monotonicity of the collinearity locus at (16,7) "
             "t=10 (cloud level 6): every collinear triple has equal "
             "pairwise intersections (Lemma F); Bezout-compatible "
             "triples have residual sigma >= 4 = e+1 (Lemma S)",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish.subgroup"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_excess_monotonicity.py",
}

import itertools
import numpy as np
import vanish

p, s, tsub = 65537, 16, 6                  # cloud level: 6-subsets (t = 10)
dom = vanish.subgroup(p, s)

subs = list(itertools.combinations(range(s), tsub))
N = len(subs)
print(f"cloud: {N} points at level {tsub} (t = {s - tsub}, e = {s - tsub - 7})")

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

rng = np.random.default_rng(20260808)
M = (1 << 61) - 1
R = rng.integers(1, M, size=2 * tsub + 1, dtype=np.int64)

keys, iis, jjs = [], [], []
for i in range(N - 1):
    d = (pts[i+1:] - pts[i]) % p
    n = d.shape[0]
    lead = (d != 0).argmax(axis=1)
    lv = d[np.arange(n), lead]
    dn = d * inv[lv][:, None] % p
    base = (pts[i] - pts[i][lead][:, None] * dn) % p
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

starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
ends = np.r_[starts[1:], len(keys)]
masks = [sum(1 << ix for ix in T) for T in subs]

def collinear(a, b, c):
    d1 = (pts[b] - pts[a]) % p
    d2 = (pts[c] - pts[a]) % p
    nz = np.flatnonzero(d1)
    if len(nz) == 0:
        return True
    lam = d2[nz[0]] * inv[d1[nz[0]]] % p
    return bool(np.all((d2 - lam * d1) % p == 0))

lines = triples = f_violations = 0
bezout = []
sigma_hist = {}
for st, en in zip(starts, ends):
    if en - st < 3:
        continue
    members = sorted(set(iis[st:en]) | set(jjs[st:en]))
    a, b = members[0], members[1]
    on_line = [m for m in members if m in (a, b) or collinear(a, b, m)]
    if len(on_line) < 3:
        continue
    lines += 1
    for T3 in itertools.combinations(on_line, 3):
        mx, my, mz = (masks[x] for x in T3)
        ints = sorted(bin(u & v).count("1")
                      for u, v in ((mx, my), (mx, mz), (my, mz)))
        core = bin(mx & my & mz).count("1")
        triples += 1
        # Lemma F: pairwise intersections all equal the triple core
        if not (ints[0] == ints[2] == core):
            f_violations += 1
        sigma = tsub - core
        if ints[-1] <= 2:                  # Bezout-compatible at t = 10
            sigma_hist[sigma] = sigma_hist.get(sigma, 0) + 1
            bezout.append((T3, core, sigma))

print(f"lines with >= 3 cloud points: {lines}")
print(f"collinear triples: {triples}; Lemma-F violations: {f_violations}")
print(f"Bezout-compatible triples (all pairwise <= 2): {len(bezout)}; "
      f"sigma histogram: {dict(sorted(sigma_hist.items()))}")

assert f_violations == 0, "Lemma F violated on realized triples"
min_sigma = min(sigma_hist) if sigma_hist else None
assert min_sigma is None or min_sigma >= 4, \
    f"Lemma S violated: Bezout-compatible seed of size {min_sigma} < e+1 = 4"
print(f"\nGATE PASS: F holds on all {triples} realized triples; "
      f"minimal Bezout-compatible seed size = {min_sigma} "
      f"(Lemma S demands >= 4) — the level-3 seeds vanished from the "
      f"codeword-compatible locus exactly as excess monotonicity predicts")
