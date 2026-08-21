"""Gate: seed anatomy — the antipodal profile law, the tower
bijection, and the phi-identities (WINDOWED-RECURRENCE round 5).

A member of a seed is ANTIPODAL if its support contains a pair
{b, -b} (cyclic index gap s/2). Claims gated here:

1. PROFILE CENSUS (a per-domain fact at s <= 32, NOT a universal
   law — the (0,0,1) stratum appears at mu_64, see
   gate_seed_phi_census.py): per-member antipodal-pair counts
   (sorted) are exactly (0,1,1) at sigma=3 and (1,1,1) or (2,2,2)
   at sigma=4; at sigma=2 the profiles are (0,0,0)/(1,0,0)/(1,1,1)
   with the (1,1,1) stratum EXACTLY C(s/2, 3) (the vacuity law:
   sigma=1 is vacuously dependent, so every disjoint triple of
   antipodal pairs descends — this one IS a theorem).
2. TOWER BIJECTION: the (2,2,2) stratum at sigma=4 (all members
   even) equals the sigma=2 census at the half domain, seed-for-seed
   and orbit-for-orbit: 40/6 orbits (mu_16 <- mu_8), 1328/88
   (mu_32 <- mu_16).
3. LEMMA PHI: with phi_a(z) = (z-a)/(z+a), each antipodal pair
   {a,-a} in one member forces equal phi_a-products of the OTHER two
   members' roots (pairs there cancel: phi_a(b)phi_a(-b) = 1).
   Zero failures across every sigma=3 and sigma=4 (1,1,1) orbit.
4. DETERMINATION (sigma=3 solved): the two identities cross —
   phi_a(u)phi_a(v)phi_a(w) = phi_a(n), phi_b(...) = phi_b(m) — so
   (a, b, u, v, w) determine the spares rationally; enumerating them
   and testing mu_s-membership REBUILDS THE CENSUS EXACTLY: 64 at
   mu_16, 1920 at mu_32.
5. MONOMIAL LAW: (uvw)^2 mn = (ab)^4 on every sigma=3 seed.
"""

GATE = {
    "labels": ["splice:seed-anatomy"],
    "notes": "seed anatomy at mu_8..mu_32: antipodal profile census, "
             "tower bijection of the (2,2,2) stratum to the half domain, "
             "Lemma phi identities, rational determination rebuilds the "
             "sigma=3 census (64, 1920), monomial law (uvw)^2 mn = "
             "(ab)^4",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish.subgroup", "vanish.e_syms"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_seed_anatomy.py",
}

import itertools
from collections import Counter
from math import comb
import numpy as np
import vanish

p = 65537
M = (1 << 61) - 1

inv = np.zeros(p, dtype=np.int64)
inv[1] = 1
for a in range(2, p):
    inv[a] = (-(p // a) * inv[p % a]) % p


def build_cloud(s, sig):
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
                if collinear(a, x, y):
                    found.add(frozenset((ma, masks[x], masks[y])))
    return found


def _rot(m, g, s):
    return ((m << g) | (m >> (s - g))) & ((1 << s) - 1) if g else m


def _canon_triple(t3, s):
    return min(tuple(sorted(_rot(m, g, s) for m in t3)) for g in range(s))


def _orbit_size(t3, s):
    return len({tuple(sorted(_rot(m, g, s) for m in t3)) for g in range(s)})


def census_orbit(s, sig, pts, masks):
    canon = [i for i, m in enumerate(masks)
             if min(_rot(m, g, s) for g in range(s)) == m]
    tri = census_anchor(sig, pts, masks, anchors=canon)
    orbits = {_canon_triple(t, s) for t in tri}
    total = sum(_orbit_size(t, s) for t in orbits)
    return total, sorted(orbits)


def inv_mod(x):
    return pow(int(x) % p, p - 2, p)


def phi(a, z):
    return (z - a) * inv_mod(z + a) % p


def members(t3, s, dom):
    """(clean root lists, [(pair value a, spare roots), ...])."""
    clean, anti = [], []
    for m in t3:
        ap = m & _rot(m, s // 2, s)
        idxs = [i for i in range(s) if m >> i & 1]
        if ap == 0:
            clean.append([int(dom[i]) for i in idxs])
        else:
            pj = [i for i in range(s) if ap >> i & 1]
            spare = [i for i in idxs if i not in pj]
            anti.append((int(dom[pj[0]]), [int(dom[i]) for i in spare]))
    return clean, anti


# ---- 1 + 2: profile law, vacuity law, tower bijection ----
ORB = {}
for s, sig in [(8, 2), (16, 2), (32, 2), (16, 3), (32, 3), (16, 4), (32, 4)]:
    pts, masks = build_cloud(s, sig)
    total, orbits = census_orbit(s, sig, pts, masks)
    ORB[(s, sig)] = orbits
    prof = Counter()
    for t3 in orbits:
        pr = tuple(sorted(bin(m & _rot(m, s // 2, s)).count("1") // 2
                          for m in t3))
        prof[pr] += _orbit_size(t3, s)
    print(f"mu_{s} sigma={sig}: {total} seeds, profiles {dict(prof)}")
    if sig == 2:
        assert set(prof) <= {(0, 0, 0), (0, 0, 1), (1, 1, 1)}
        assert prof[(1, 1, 1)] == comb(s // 2, 3), "vacuity law failed"
    if sig == 3:
        assert set(prof) == {(0, 1, 1)}, f"profile law failed: {dict(prof)}"
    if sig == 4:
        assert set(prof) == {(1, 1, 1), (2, 2, 2)}, \
            f"profile law failed: {dict(prof)}"

for s in (16, 32):
    even = [t3 for t3 in ORB[(s, 4)]
            if all(bin(m & _rot(m, s // 2, s)).count("1") == 4 for m in t3)]
    n_even = sum(_orbit_size(t3, s) for t3 in even)
    half_total = sum(_orbit_size(t3, s // 2) for t3 in ORB[(s // 2, 2)])
    assert (n_even, len(even)) == (half_total, len(ORB[(s // 2, 2)])), \
        f"tower bijection failed at mu_{s}"
    print(f"tower bijection mu_{s} sigma=4 even <-> mu_{s//2} sigma=2: "
          f"{n_even} seeds / {len(even)} orbits both sides")

# ---- 3 + 5: Lemma Phi and the monomial law on observed seeds ----
for s in (16, 32):
    dom = vanish.subgroup(p, s)
    bad_phi = bad_mono = 0
    for t3 in ORB[(s, 3)]:
        clean, anti = members(t3, s, dom)
        (u, v, w) = clean[0]
        (a, [m_]), (b, [n_]) = anti
        if phi(a, u) * phi(a, v) % p * phi(a, w) % p != phi(a, n_) or \
           phi(b, u) * phi(b, v) % p * phi(b, w) % p != phi(b, m_):
            bad_phi += 1
        if (u * v % p * w % p) ** 2 % p * m_ % p * n_ % p != \
                pow(a * b % p, 4, p):
            bad_mono += 1
    for t3 in ORB[(s, 4)]:
        clean, anti = members(t3, s, dom)
        if clean or not all(len(sp) == 2 for _, sp in anti):
            continue                        # (1,1,1) stratum only
        for i in range(3):
            a = anti[i][0]
            pr = [1, 1]
            others = [x for j, x in enumerate(anti) if j != i]
            for t, (_, sp) in enumerate(others):
                for r in sp:
                    pr[t] = pr[t] * phi(a, r) % p
            if pr[0] != pr[1]:
                bad_phi += 1
    assert bad_phi == 0 and bad_mono == 0, (bad_phi, bad_mono)
    print(f"mu_{s}: phi-identities and monomial law hold on every orbit")

# ---- 4: the determination lemma rebuilds the sigma=3 census ----
for s, expect in [(16, 64), (32, 1920)]:
    dom = vanish.subgroup(p, s)
    domset = set(int(x) for x in dom)
    found = set()
    for ai in range(s // 2):
        a = int(dom[ai])
        for bi in range(s // 2):
            if bi == ai:
                continue
            b = int(dom[bi])
            pairset = {a, p - a, b, p - b}
            for uvw in itertools.combinations(range(s), 3):
                U = [int(dom[i]) for i in uvw]
                if any(x in pairset for x in U):
                    continue
                Ka = Kb = 1
                for x in U:
                    Ka = Ka * phi(a, x) % p
                    Kb = Kb * phi(b, x) % p
                if Ka == 1 or Kb == 1:
                    continue
                n_ = a * (1 + Ka) % p * inv_mod(1 - Ka) % p
                m_ = b * (1 + Kb) % p * inv_mod(1 - Kb) % p
                if n_ not in domset or m_ not in domset:
                    continue
                allr = set(U) | pairset | {m_, n_}
                if len(allr) < 9:           # 3 + 4 + 2 distinct roots
                    continue
                found.add(frozenset((frozenset(U),
                                     frozenset((a, p - a, m_)),
                                     frozenset((b, p - b, n_)))))
    assert len(found) == expect, f"phi-enumeration: {len(found)} != {expect}"
    print(f"mu_{s}: phi-enumeration rebuilds the census exactly ({expect})")

print("\nGATE PASS: profile law, vacuity law C(s/2,3), tower bijection, "
      "Lemma Phi, monomial law, and the sigma=3 determination lemma "
      "all hold at mu_16 and mu_32")
