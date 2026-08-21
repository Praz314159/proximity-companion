"""Gate: the seed census at mu_16 and mu_32 — the minimal-seed list
caps at sigma = 4 per domain.

A seed at size sigma = three PAIRWISE-DISJOINT sigma-subsets whose
cloud points are affinely collinear (any such triple is minimal:
core promotion needs a common part, which disjointness forbids).
The Seed Size Theorem (WINDOWED-RECURRENCE round 4) predicts a
per-domain-uniform cap sigma <= 4; with Lemma S this kills
Bezout-compatible collinearity at every cell with excess e >= 4 over
a domain where the cap is verified. The seed FAMILY grows with the
domain (60 dilation orbits at mu_32 sigma = 3 vs 4 at mu_16), so the
cap — not a fixed list — is the theorem's shape.

Three engines, cross-pinned wherever two can run:
  A (pairs)  — global line-hash over all point pairs (the original
               committed machinery; memory O(N^2), small clouds only).
  B (anchor) — least-member anchored direction grouping: {a < x < y}
               collinear iff x, y share a direction group at anchor a;
               every candidate re-verified exactly, memory O(N sigma).
  C (orbit)  — engine B anchored at canonical dilation-orbit
               representatives only. Rotation j -> j+1 multiplies all
               roots by zeta, acting on cloud coordinates as the fixed
               invertible diagonal map e_j -> zeta^j e_j — linear, so
               collinearity descends; it permutes index supports, so
               disjointness descends. Found triples are deduped by
               canonical form and expanded by EXPLICIT orbit size
               (orbits can be short: 72 at mu_16 sigma = 4 is not a
               multiple of 16).

Cross-pins: mu_16 {sigma 3: 64 = 4 orbits, sigma 4: 72 = 8 orbits,
sigma 5: 0} on A, B, C; mu_32 sigma 3 = 1,920 = 60 orbits on A, B,
C; mu_32 sigma 4 = 4,336 = 182 orbits on B = C. THE FINDING: mu_32
sigma 5 = ZERO (engine C; the 2e10-pair brute force reduced to 6,293
canonical anchors) — the cap sigma <= 4 holds at the second domain,
so Bezout-compatible collinearity dies at every cell over mu_32 with
excess e >= 5, and the linear layer closes there unconditionally.
"""

GATE = {
    "labels": ["splice:seed-census"],
    "notes": "seed census at mu_16 and mu_32, three cross-pinned engines "
             "(pairs/anchor/orbit): mu_16 {3:64, 4:72, 5:0}, mu_32 "
             "{3:1920, 4:4336, 5:0}; the cap sigma <= 4 holds at the "
             "second domain",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish.subgroup", "vanish.e_syms"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_seed_census.py",
}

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


def census_pairs(sig, pts, masks):
    """Engine A: the original committed machinery, verbatim —
    global line hash over all point pairs, groups >= 3 inspected."""
    N = pts.shape[0]
    rng = np.random.default_rng(20260808 + sig)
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
    collinear = make_collinear(pts)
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
            mx, my, mz = (masks[x] for x in T3)
            if mx & my or mx & mz or my & mz:
                continue
            seeds += 1
    return seeds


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


# (s, sigma, engines to run, pinned total, pinned orbit count);
# a None pin is a finding reported for baking in once measured.
CELLS = [
    (16, 3, "ABC", 64, 4),
    (16, 4, "ABC", 72, 8),
    (16, 5, "ABC", 0, 0),
    (32, 3, "ABC", 1920, 60),
    (32, 4, "BC", 4336, 182),
    (32, 5, "C", 0, 0),        # THE FINDING: the cap's second domain
]

for s, sig, engines, pin, pin_orb in CELLS:
    pts, masks = build_cloud(s, sig)
    got = {}
    if "A" in engines:
        got["A"] = census_pairs(sig, pts, masks)
    if "B" in engines:
        got["B"] = len(census_anchor(sig, pts, masks))
    orbits = None
    if "C" in engines:
        got["C"], orbits = census_orbit(s, sig, pts, masks)
    vals = sorted(set(got.values()))
    tag = f"(cross-pin: expect {pin})" if pin is not None else "(THE FINDING)"
    print(f"mu_{s} sigma = {sig}: {got} seeds, "
          f"{len(orbits) if orbits is not None else '-'} orbits {tag}")
    assert len(vals) == 1, f"engine disagreement at mu_{s} sigma={sig}: {got}"
    if pin is not None:
        assert vals[0] == pin, \
            f"cross-pin failed at mu_{s} sigma={sig}: {vals[0]} != {pin}"
    if pin_orb is not None and orbits is not None:
        assert len(orbits) == pin_orb, \
            f"orbit pin failed at mu_{s} sigma={sig}: {len(orbits)} != {pin_orb}"

print("\nGATE: engines agree and cross-pins hold at every cell; "
      "the mu_32 sigma = 5 line is the cap's second domain")
