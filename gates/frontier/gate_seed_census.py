"""Gate: the seed census at s = 16 — is the minimal-seed list bounded?

A seed at size sigma = three PAIRWISE-DISJOINT sigma-subsets whose
cloud points are affinely collinear (any such triple is minimal:
core promotion needs a common part, which disjointness forbids).
Cross-pins: the classified locus demands exactly 64 seeds at sigma=3
and 72 at sigma=4. The finding: the sigma=5 count — zero would be
the first strong evidence for the Seed Size Theorem's cap.
"""
import itertools
import numpy as np
import vanish

p, s = 65537, 16
dom = vanish.subgroup(p, s)
inv = np.zeros(p, dtype=np.int64)
inv[1] = 1
for a in range(2, p):
    inv[a] = (-(p // a) * inv[p % a]) % p

def census(sig):
    subs = list(itertools.combinations(range(s), sig))
    N = len(subs)
    pts = np.zeros((N, sig), dtype=np.int64)
    for i, T in enumerate(subs):
        c = [1]
        for ix in T:
            x = dom[ix]
            c = [(c[j] if j < len(c) else 0) +
                 (x * c[j-1] if j >= 1 else 0) for j in range(len(c) + 1)]
            c = [v % p for v in c]
        pts[i] = c[1:]
    masks = np.array([sum(1 << ix for ix in T) for T in subs])
    rng = np.random.default_rng(20260808 + sig)
    M = (1 << 61) - 1
    R = rng.integers(1, M, size=2 * sig + 1, dtype=np.int64)
    keys, iis, jjs = [], [], []
    for i in range(N - 1):
        d = (pts[i+1:] - pts[i]) % p
        n = d.shape[0]
        lead = (d != 0).argmax(axis=1)
        lv = d[np.arange(n), lead]
        dn = d * inv[lv][:, None] % p
        base = (pts[i] - pts[i][lead][:, None] * dn) % p
        h = (R[0] * lead) % M
        for c in range(sig):
            h = (h + R[1+c] * dn[:, c] + R[1+sig+c] * base[:, c]) % M
        keys.append(h)
        iis.append(np.full(n, i, dtype=np.int32))
        jjs.append(np.arange(i+1, N, dtype=np.int32))
    keys = np.concatenate(keys)
    iis = np.concatenate(iis)
    jjs = np.concatenate(jjs)
    order = np.argsort(keys, kind="stable")
    keys, iis, jjs = keys[order], iis[order], jjs[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    ends = np.r_[starts[1:], len(keys)]

    def collinear(a, b, c):
        d1 = (pts[b] - pts[a]) % p
        d2 = (pts[c] - pts[a]) % p
        nz = np.flatnonzero(d1)
        if len(nz) == 0:
            return True
        lam = d2[nz[0]] * inv[d1[nz[0]]] % p
        return bool(np.all((d2 - lam * d1) % p == 0))

    seeds = 0
    for st, en in zip(starts, ends):
        if en - st < 3:
            continue
        members = sorted(set(iis[st:en]) | set(jjs[st:en]))
        a, b = members[0], members[1]
        on_line = [m for m in members if m in (a, b) or collinear(a, b, m)]
        if len(on_line) < 3:
            continue
        for T3 in itertools.combinations(on_line, 3):
            mx, my, mz = (int(masks[x]) for x in T3)
            if mx & my or mx & mz or my & mz:
                continue
            seeds += 1
    return seeds

for sig, expect in [(3, 64), (4, 72), (5, None)]:
    n = census(sig)
    tag = f"(cross-pin: expect {expect})" if expect is not None else "(THE FINDING)"
    print(f"sigma = {sig}: {n} disjoint collinear triples {tag}")
    if expect is not None:
        assert n == expect, f"cross-pin failed at sigma={sig}: {n} != {expect}"
print("\nGATE: cross-pins hold; the sigma = 5 line is the finding")
