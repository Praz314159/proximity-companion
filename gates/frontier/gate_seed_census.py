"""Gate: the seed census at mu_16 and mu_32 for sigma <= 5.

A seed at size sigma = three pairwise-disjoint sigma-subsets whose
cloud points are affinely collinear (any such triple is minimal:
core promotion needs a common part, which disjointness forbids).
This gate is a census of the seed counts at sigma = 3, 4, 5 over the
two domains, cross-pinned across three engines.  It is not a cap
statement: sigma = 6 at mu_32 is nonempty by tower pullback of the
mu_16 sigma = 3 seeds, so no per-domain-uniform cap sigma <= 4 or 5
holds and nothing here closes a linear layer.  The seed family grows
with the domain (60 dilation orbits at mu_32 sigma = 3 vs 4 at
mu_16).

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
               canonical form and expanded by explicit orbit size
               (orbits can be short: 72 at mu_16 sigma = 4 is not a
               multiple of 16).

Cross-pins: mu_16 {sigma 3: 64 = 4 orbits, sigma 4: 72 = 8 orbits,
sigma 5: 0} on A, B, C; mu_32 sigma 3 = 1,920 = 60 orbits on A, B,
C; mu_32 sigma 4 = 4,336 = 182 orbits on B = C; mu_32 sigma 5 = 0
(engine C; the 2e10-pair brute force reduced to 6,293 canonical
anchors).  The engine is shared with gate_seed_anatomy.py via
_seeds.py.
"""

GATE = {
    "labels": ["splice:seed-census"],
    "notes": "seed census at mu_16 and mu_32 for sigma <= 5, three "
             "cross-pinned engines (pairs/anchor/orbit): mu_16 {3:64, "
             "4:72, 5:0}, mu_32 {3:1920, 4:4336, 5:0}; a census, not a "
             "cap (sigma = 6 at mu_32 is nonempty by tower pullback)",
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

from _seeds import (p, M, inv, build_cloud, make_collinear, census_anchor,
                    _rot, _canon_triple, _orbit_size, census_orbit)


def census_pairs(sig, pts, masks):
    """Engine A: the original committed machinery, verbatim:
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


# (s, sigma, engines to run, pinned total, pinned orbit count);
# a None pin is a finding reported for baking in once measured.
CELLS = [
    (16, 3, "ABC", 64, 4),
    (16, 4, "ABC", 72, 8),
    (16, 5, "ABC", 0, 0),
    (32, 3, "ABC", 1920, 60),
    (32, 4, "BC", 4336, 182),
    (32, 5, "C", 0, 0),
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
    tag = f"(cross-pin: expect {pin})" if pin is not None else "(unpinned)"
    print(f"mu_{s} sigma = {sig}: {got} seeds, "
          f"{len(orbits) if orbits is not None else '-'} orbits {tag}")
    assert len(vals) == 1, f"engine disagreement at mu_{s} sigma={sig}: {got}"
    if pin is not None:
        assert vals[0] == pin, \
            f"cross-pin failed at mu_{s} sigma={sig}: {vals[0]} != {pin}"
    if pin_orb is not None and orbits is not None:
        assert len(orbits) == pin_orb, \
            f"orbit pin failed at mu_{s} sigma={sig}: {len(orbits)} != {pin_orb}"

print("\nGATE: engines agree and cross-pins hold at every cell "
      "(sigma <= 5 census at mu_16 and mu_32)")
