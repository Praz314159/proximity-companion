"""Gate: census of mixed-size seeds at mu_16 and mu_32, and of
equal-size seeds at sigma = 6, 7 on mu_16.

Lemma M (working notes): a seed dependence with member sizes
sigma_1 <= sigma_2 <= sigma_3 forces sigma_2 = sigma_3 (top
coefficient), and for sigma_1 < sigma_2 the small member is
determined: E_1 propto P_3 E_2 - P_2 E_3. Mixed seeds are therefore
membership statistics with zero codimension of freedom. This gate
is the census of those statistics at the censused domains:

  mu_16: mixed (3,3,4) (3,4,4) (4,4,5) (4,5,5) (5,5,6) (5,6,6)
         (6,6,7) (6,7,7) all zero; equal sigma = 6, 7 zero.
  mu_32: mixed (3,3,4) (3,4,4) zero ((3,4,5) zero identically by
         Lemma M(i)).

Positive controls run first: the same machinery at mu_16 with equal
sizes (3,3,3) must return 64 and (4,4,4) must return 72, the minimal
seed counts pinned by gate_seed_census.py; a zero census is only
meaningful once the engine has found the seeds that exist.

Consequence at cell (16,7,9): no mixed-level degenerate triple
exists for any word; the flip list's 8 core-candidate triples (all
mixed, sizes (3,4,4)) were census-impossible before the list
structure entered; the heaviness-exclusion residue is the
equal-level design-rigidity statement only.
"""

GATE = {
    "labels": ["splice:seed-mixed"],
    "notes": "mixed-size seed census: empty at mu_16 (all (a,b,b) up "
             "to (6,7,7)) and mu_32 ((3,3,4),(3,4,4)); equal sigma=6,7 "
             "empty on mu_16; positive controls (3,3,3)=64, (4,4,4)=72 "
             "(Lemma M: mixed seeds have zero codimension of freedom)",
    "status": "FRONTIER",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": ["vanish.subgroup", "vanish.e_syms"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_seed_mixed.py",
}

import itertools
import numpy as np
import vanish

P = 65537
M = (1 << 61) - 1

inv = np.zeros(P, dtype=np.int64)
inv[1] = 1
for a in range(2, P):
    inv[a] = (-(P // a) * inv[P % a]) % P


def build_level(s, sig, width, dom):
    subs = list(itertools.combinations(range(s), sig))
    rows = np.array([[dom[i] for i in T] for T in subs], dtype=np.uint64)
    es = np.asarray(vanish.e_syms(P, rows), dtype=np.int64)
    pts = np.zeros((len(subs), width), dtype=np.int64)
    pts[:, :es.shape[1]] = es
    masks = np.array([sum(1 << i for i in T) for T in subs], dtype=np.int64)
    return pts, masks


def census_mixed(s, sizes, dom):
    """Count disjoint-support dependent triples with the given size
    multiset (anchored on the smallest level, exact verification)."""
    s1 = sizes[0]
    width = sizes[-1] + 1
    lv = {sz: build_level(s, sz, width, dom) for sz in set(sizes)}
    A_pts, A_masks = lv[s1]
    pool = [(lv[sz][0], lv[sz][1], sz) for sz in sorted(set(sizes))
            if sz != s1 or sizes.count(s1) > 1]
    pool_pts = np.concatenate([p for p, _, _ in pool])
    pool_masks = np.concatenate([m for _, m, _ in pool])
    pool_sz = np.concatenate([np.full(len(m), sz) for _, m, sz in pool])
    rng = np.random.default_rng(1)
    R = rng.integers(1, M, size=width, dtype=np.int64)
    seen = set()
    for ai in range(len(A_masks)):
        m1 = int(A_masks[ai])
        idx = np.flatnonzero((pool_masks & m1) == 0)
        d = (pool_pts[idx] - A_pts[ai]) % P
        n = d.shape[0]
        lead = (d != 0).argmax(axis=1)
        lvv = d[np.arange(n), lead]
        dn = d * inv[lvv][:, None] % P
        h = (R[0] * lead) % M
        for c in range(width):
            h = (h + R[c] * dn[:, c]) % M
        order = np.argsort(h, kind="stable")
        hs = h[order]
        starts = np.flatnonzero(np.r_[True, hs[1:] != hs[:-1]])
        ends = np.r_[starts[1:], len(hs)]
        for gi in np.flatnonzero((ends - starts) >= 2):
            js = idx[order[starts[gi]:ends[gi]]]
            for x, y in itertools.combinations(js.tolist(), 2):
                if pool_masks[x] & pool_masks[y]:
                    continue
                if sorted([s1, int(pool_sz[x]), int(pool_sz[y])]) != \
                        sorted(sizes):
                    continue
                d1 = (pool_pts[x] - A_pts[ai]) % P
                d2 = (pool_pts[y] - A_pts[ai]) % P
                nz = np.flatnonzero(d1)
                lam = d2[nz[0]] * inv[d1[nz[0]]] % P
                if np.all((d2 - lam * d1) % P == 0):
                    seen.add(frozenset((m1, int(pool_masks[x]),
                                        int(pool_masks[y]))))
    return len(seen)


dom16 = [int(x) for x in vanish.subgroup(P, 16)]

# positive controls: the engine must find the known minimal seeds
for sizes, expect in [((3, 3, 3), 64), ((4, 4, 4), 72)]:
    n = census_mixed(16, sizes, dom16)
    print(f"mu_16 control {sizes}: {n} seeds (expect {expect})", flush=True)
    assert n == expect, f"positive control failed at {sizes}: {n} != {expect}"

for sizes in [(3, 3, 4), (3, 4, 4), (4, 4, 5), (4, 5, 5),
              (5, 5, 6), (5, 6, 6), (6, 6, 7), (6, 7, 7)]:
    n = census_mixed(16, sizes, dom16)
    print(f"mu_16 mixed {sizes}: {n} seeds", flush=True)
    assert n == 0, f"mixed seed found at mu_16 {sizes}"

# equal-size cap closure at mu_16: sigma = 6, 7 (via the same
# machinery, equal sizes)
for sig in (6, 7):
    n = census_mixed(16, (sig, sig, sig), dom16)
    print(f"mu_16 equal sigma={sig}: {n} seeds", flush=True)
    assert n == 0, f"equal-size seed found at mu_16 sigma={sig}"

dom32 = [int(x) for x in vanish.subgroup(P, 32)]
for sizes in [(3, 3, 4), (3, 4, 4)]:
    n = census_mixed(32, sizes, dom32)
    print(f"mu_32 mixed {sizes}: {n} seeds", flush=True)
    assert n == 0, f"mixed seed found at mu_32 {sizes}"

print("\nGATE PASS: positive controls hold; mixed-size seeds empty at "
      "both censused domains and equal sigma = 6, 7 empty at mu_16; no "
      "mixed-level degenerate triple exists at cell (16,7,9) for any "
      "word")
