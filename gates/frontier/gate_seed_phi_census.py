"""Gate: the phi-collision census at mu_64 — the profile law breaks,
the cap's >=2-pair front holds (WINDOWED-RECURRENCE round 5.9).

The phi-calculus turns seed search into collision search: a sigma=3
seed whose third member carries the pair {a,-a} is a collision
prod phi_a(T1) = prod phi_a(T2) between disjoint 3-subsets, with the
spare m DETERMINED as the remaining root of the pencil member
through a (product of roots = -a^2 m). This reaches mu_64 — far
beyond the O(N^2) cloud engines — and finds EVERY sigma=3 seed with
at least one antipodal pair ((1,1,1) is analytically empty:
phi_a is injective, so a pair in one member with single free roots
in the other two forces a support collision).

Pinned findings:
- s=32 reproduction: 1,920 seeds, all (0,1,1), 60 orbits — matches
  gate_seed_census.py exactly, by a DIFFERENT algorithm.
- s=64: 34,240 seeds with >= 1 pair in 535 orbits, profile split
  {(0,1,1): 25,856, (0,0,1): 8,384}. THE (0,0,1) STRATUM IS
  NONEMPTY: the s <= 32 profile law is finite-size suppression, not
  an obstruction — sub-balanced profiles populate as the domain
  grows. (The pair-free (0,0,0) stratum is outside this
  instrument's reach; mu_64's total sigma=3 census is therefore a
  lower bound here.)
- sigma=5 profile (2,1,1) — the only >=2-pair profile not killed by
  phi-injectivity ((2,2,1), (2,2,2) collide supports analytically) —
  has ZERO members at BOTH s=32 and s=64; indeed zero 2-D identity
  collisions fire at all, against ~67 expected at s=64 under the
  uniform model: the paired identities are strongly anti-correlated
  on disjoint triples. The cap's >=2-pair front holds at mu_64.
"""

GATE = {
    "labels": ["splice:seed-phi-census"],
    "notes": "phi-collision seed census reaching mu_64: reproduces s=32 "
             "(1920 seeds, 60 orbits) by a different algorithm; (0,0,1) "
             "stratum nonempty at s=64 (profile law = suppression); "
             "sigma=5 (2,1,1) empty at both domains",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish.subgroup"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_seed_phi_census.py",
}

import itertools
import time
from collections import Counter, defaultdict
import numpy as np
import vanish

p = 65537


def inv_mod(x):
    return pow(int(x) % p, p - 2, p)


def sigma3_census(s):
    """All sigma=3 seeds with >= 1 antipodal pair, via phi-collisions.
    Returns (seed count, profile Counter, orbit count)."""
    dom = [int(x) for x in vanish.subgroup(p, s)]
    domset = set(dom)
    seeds = set()
    prof = Counter()
    for ai in range(s // 2):
        a = dom[ai]
        na = p - a
        elems = [v for v in dom if v != a and v != na]
        pa = {v: (v - a) * inv_mod(v + a) % p for v in elems}
        buckets = defaultdict(list)
        for T in itertools.combinations(elems, 3):
            buckets[pa[T[0]] * pa[T[1]] % p * pa[T[2]] % p].append(T)
        for k, ts in buckets.items():
            if len(ts) < 2 or k == 1:
                continue
            for T1, T2 in itertools.combinations(ts, 2):
                if set(T1) & set(T2):
                    continue
                F1a = F2a = 1
                for r in T1:
                    F1a = F1a * (a - r) % p
                for r in T2:
                    F2a = F2a * (a - r) % p
                L = (F2a - F1a) % p
                if L == 0:
                    continue
                e3_1 = T1[0] * T1[1] % p * T1[2] % p
                e3_2 = T2[0] * T2[1] % p * T2[2] % p
                C0 = (F2a * (p - e3_1) + F1a * e3_2) % p
                m = C0 * inv_mod(a * a % p * L % p) % p
                if m not in domset or m in (a, na) or m in T1 or m in T2:
                    continue
                trip = frozenset((frozenset(T1), frozenset(T2),
                                  frozenset((a, na, m))))
                if trip in seeds:
                    continue
                seeds.add(trip)
                pr = tuple(sorted(
                    sum(1 for v in mem if (p - v) % p in mem) // 2
                    for mem in trip))
                prof[pr] += 1
    gg = dom[1]

    def key(trip):
        return sorted(sorted(mem) for mem in trip)

    canon = set()
    for t in seeds:
        best, cur = key(t), t
        for _ in range(s - 1):
            cur = frozenset(frozenset(v * gg % p for v in mem) for mem in cur)
            best = min(best, key(cur))
        canon.add(tuple(tuple(m) for m in best))
    return len(seeds), prof, len(canon)


def sigma5_211(s):
    """sigma=5 profile (2,1,1) census via 2-D phi-collisions.
    Returns (identity collisions, full seeds)."""
    dom = [int(x) for x in vanish.subgroup(p, s)]
    domset = set(dom)
    ncoll = 0
    hits = []
    for ai, aj in itertools.combinations(range(s // 2), 2):
        a, a2 = dom[ai], dom[aj]
        pset1 = {a, p - a, a2, p - a2}
        elems = [v for v in dom if v not in pset1]
        pa = {v: (v - a) * inv_mod(v + a) % p for v in elems}
        pa2 = {v: (v - a2) * inv_mod(v + a2) % p for v in elems}
        buckets = defaultdict(list)
        for T in itertools.combinations(elems, 3):
            buckets[(pa[T[0]] * pa[T[1]] % p * pa[T[2]] % p,
                     pa2[T[0]] * pa2[T[1]] % p * pa2[T[2]] % p)].append(T)
        for k, ts in buckets.items():
            if len(ts) < 2:
                continue
            for T1, T2 in itertools.combinations(ts, 2):
                if set(T1) & set(T2):
                    continue
                ncoll += 1
                used0 = pset1 | set(T1) | set(T2)
                for b in elems:
                    if b in used0 or (p - b) % p in used0:
                        continue
                    Kb = 1
                    for r in T2:
                        Kb = Kb * (r - b) % p * inv_mod(r + b) % p
                    if Kb == 1:
                        continue
                    f = b * (1 + Kb) % p * inv_mod(1 - Kb) % p
                    if f not in domset or f in used0 or f in (b, p - b):
                        continue
                    A = [1]
                    B = [1]
                    for m in T1:
                        A = [int(x) % p for x in np.polymul(A, [1, m]).tolist()]
                        B = [int(x) % p for x in np.polymul(B, [p - 1, m]).tolist()]
                    dif = np.polysub(np.polymul([p - 1, f], A),
                                     np.polymul([1, f], B))
                    coeffs = [int(x) % p for x in dif.tolist()]
                    for c in domset:
                        acc = 0
                        for cf in coeffs:
                            acc = (acc * c + cf) % p
                        if acc:
                            continue
                        allr = used0 | {f, b, p - b, c, (p - c) % p}
                        if len(allr) == 15:
                            hits.append((a, a2, f, b, c, T1, T2))
    return ncoll, hits


t0 = time.time()
for s, (pin_n, pin_prof, pin_orb) in [
        (32, (1920, {(0, 1, 1): 1920}, 60)),
        (64, (34240, {(0, 1, 1): 25856, (0, 0, 1): 8384}, 535))]:
    n, prof, orb = sigma3_census(s)
    print(f"s={s} sigma=3 (>=1 pair): {n} seeds, {dict(prof)}, {orb} orbits "
          f"({time.time()-t0:.0f}s)")
    assert (n, dict(prof), orb) == (pin_n, pin_prof, pin_orb), \
        f"cross-pin failed at s={s}"

for s in (32, 64):
    ncoll, hits = sigma5_211(s)
    print(f"s={s} sigma=5 (2,1,1): {ncoll} identity collisions, "
          f"{len(hits)} seeds ({time.time()-t0:.0f}s)")
    assert len(hits) == 0, f"(2,1,1) seed found at s={s}: {hits[:3]}"

print("\nGATE PASS: phi-census reproduces s=32 exactly; the (0,0,1) "
      "stratum is real at mu_64 (profile law = suppression, not "
      "obstruction); sigma=5 (2,1,1) — the cap's only live >=2-pair "
      "profile — is empty at both domains")
