"""Shared seed-census engine for the frontier seed gates
(gate_seed_census, gate_seed_anatomy, gate_seed_mixed).

A seed at size sigma is three pairwise-disjoint sigma-subsets of mu_s
whose cloud points (e_1..e_sigma of prod (1 + b x)) are affinely
collinear.  The engine here is the anchored direction grouping
(engine B of gate_seed_census) and its dilation-orbit reduction
(engine C): rotation j -> j+1 acts on cloud coordinates as the fixed
invertible diagonal map e_j -> zeta^j e_j, so collinearity and
disjointness descend to orbits, and found triples are deduped by
canonical form and expanded by explicit orbit size.
"""
import itertools
import numpy as np
import vanish

p = 65537
M = (1 << 61) - 1

inv = np.zeros(p, dtype=np.int64)
inv[1] = 1
for a in range(2, p):
    inv[a] = (-(p // a) * inv[p % a]) % p


def build_cloud(s, sig):
    """Cloud points (e_1..e_sig of prod (1 + b x), b in the subset)
    and support masks for all sig-subsets of mu_s. Symmetric
    functions via vanish.e_syms (convention pinned: e_syms row =
    (e_0..e_m) of prod(1 + y x), matching the census)."""
    dom = vanish.subgroup(p, s)
    subs = list(itertools.combinations(range(s), sig))
    rows = np.array([[dom[i] for i in T] for T in subs], dtype=np.uint64)
    pts = np.asarray(vanish.e_syms(p, rows), dtype=np.int64)[:, 1:]
    masks = [sum(1 << ix for ix in T) for T in subs]
    return pts, masks


def make_collinear(pts):
    def collinear(a, b, c):
        d1 = (pts[b] - pts[a]) % p
        d2 = (pts[c] - pts[a]) % p
        nz = np.flatnonzero(d1)
        if len(nz) == 0:
            return True
        lam = d2[nz[0]] * inv[d1[nz[0]]] % p
        return bool(np.all((d2 - lam * d1) % p == 0))
    return collinear


def census_anchor(sig, pts, masks, anchors=None):
    """Engine B/C core: direction grouping at each anchor. With
    anchors=None, anchor = least member over targets of higher index
    (each seed found exactly once); with an explicit anchor list,
    targets = all other points (dedup is the caller's job). Returns
    the set of found seeds as frozensets of support masks."""
    N = pts.shape[0]
    least = anchors is None
    it = range(N - 2) if least else anchors
    rng = np.random.default_rng(20260808 + sig)
    R = rng.integers(1, M, size=sig + 1, dtype=np.int64)
    collinear = make_collinear(pts)
    found = set()
    for a in it:
        tgt = (np.arange(a + 1, N) if least
               else np.concatenate([np.arange(a), np.arange(a + 1, N)]))
        if len(tgt) < 2:
            continue
        d = (pts[tgt] - pts[a]) % p
        n = d.shape[0]
        lead = (d != 0).argmax(axis=1)
        lv = d[np.arange(n), lead]
        dn = d * inv[lv][:, None] % p
        h = (R[0] * lead) % M
        for c in range(sig):
            h = (h + R[1+c] * dn[:, c]) % M
        order = np.argsort(h, kind="stable")
        hs = h[order]
        starts = np.flatnonzero(np.r_[True, hs[1:] != hs[:-1]])
        ends = np.r_[starts[1:], len(hs)]
        ma = masks[a]
        for gi in np.flatnonzero((ends - starts) >= 2):
            js = [int(tgt[order[u]]) for u in range(starts[gi], ends[gi])
                  if masks[int(tgt[order[u]])] & ma == 0]
            for x, y in itertools.combinations(js, 2):
                if masks[x] & masks[y]:
                    continue
                if collinear(a, x, y):     # exact: hashes may merge lines
                    found.add(frozenset((ma, masks[x], masks[y])))
    return found


def _rot(m, g, s):
    return ((m << g) | (m >> (s - g))) & ((1 << s) - 1) if g else m


def _canon_triple(t3, s):
    return min(tuple(sorted(_rot(m, g, s) for m in t3)) for g in range(s))


def _orbit_size(t3, s):
    return len({tuple(sorted(_rot(m, g, s) for m in t3)) for g in range(s)})


def census_orbit(s, sig, pts, masks):
    """Engine C: engine B from canonical anchors only, then expand
    by explicit orbit sizes. Returns (total count, canonical orbits)."""
    canon = [i for i, m in enumerate(masks)
             if min(_rot(m, g, s) for g in range(s)) == m]
    tri = census_anchor(sig, pts, masks, anchors=canon)
    orbits = {_canon_triple(t, s) for t in tri}
    total = sum(_orbit_size(t, s) for t in orbits)
    return total, sorted(orbits)
