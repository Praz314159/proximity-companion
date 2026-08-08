"""Gate: mixed-size seeds are empty; the equal-size cap extends
through the full range at mu_16 (WINDOWED-RECURRENCE round 6).

Lemma M (proven, round 6.3): a seed dependence with member sizes
sigma_1 <= sigma_2 <= sigma_3 forces sigma_2 = sigma_3 (top
coefficient), and for sigma_1 < sigma_2 the small member is
DETERMINED: E_1 propto P_3 E_2 - P_2 E_3. Mixed seeds are therefore
membership statistics with zero codimension of freedom. This gate
certifies their EMPTINESS at the censused domains, plus the sigma =
6, 7 closure of the equal-size cap at mu_16:

  mu_16: mixed (3,3,4) (3,4,4) (4,4,5) (4,5,5) (5,5,6) (5,6,6)
         (6,6,7) (6,7,7) all ZERO; equal sigma = 6, 7 ZERO.
  mu_32: mixed (3,3,4) (3,4,4) ZERO ((3,4,5) zero identically by
         Lemma M(i)).

Consequence (round 6.4): at cell (16,7,9) NO mixed-level degenerate
triple exists for ANY word — the flip list's 8 core-candidate
triples (all mixed, sizes (3,4,4)) were census-impossible before
the list structure entered; the heaviness-exclusion residue is the
equal-level design-rigidity statement only.
"""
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
    pts = np.zeros((len(subs), width), dtype=np.int64)
    for i, T in enumerate(subs):
        e = [1]
        for ix in T:
            x = dom[ix]
            e = [(e[j] if j < len(e) else 0) +
                 (x * e[j - 1] if j >= 1 else 0) for j in range(len(e) + 1)]
            e = [v % P for v in e]
        pts[i, :len(e)] = e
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

print("\nGATE PASS: mixed-size seeds empty at both censused domains; "
      "equal-size cap extends through sigma = 7 at mu_16 — no "
      "mixed-level degenerate triple exists at cell (16,7,9) for any "
      "word")
