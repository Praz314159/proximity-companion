"""Zoo round 2 — separate cut size (with multiplicity) from codeword count.

For each interesting hyperplane b from census_cut_families.py, reconstruct the
word  w(x) = sum_j (-1)^j b_j x^{r-1+j}  (so that D_S(w) = <b, e(Sbar)>),
decode it exactly, and report:
    cut |Z(b)|  vs  L = #codewords  vs  agreement profile {a_f: count},
verifying the clique identity  |Z(b)| = sum_f C(a_f, 8)  on live data.

Candidates at p = 65537 (s=16, r=8, k=7):
  - control: top cut (e_8 frozen, 810) and additive cut (e_1 = 0, 70)
  - NEW?: coordinate e_4(Sbar) = 0        (cut 266, p-free)
  - NEW?: best (e_2, e_6) ratio cut       (cut 698, p-free)
  - trivial: RANSAC winner                (cut 6435 = C(15,8), expect L = 1)
  - sweep: all small-coefficient combos on even coordinates {0,2,4,6,8},
    coefficients in {-2..2}; decode the nontrivial top raw-count cuts.
"""
import json
from collections import Counter
from itertools import combinations, product

import numpy as np
import vanish

S_, R_, K_ = 16, 8, 7
M = S_ - R_
P = 65537


def e_vec(vals, p):
    e = [1] + [0] * len(vals)
    for v in vals:
        for i in range(len(vals), 0, -1):
            e[i] = (e[i] + v * e[i - 1]) % p
    return e


def modinv(a, p):
    return pow(int(a) % p, p - 2, p)


def build_cloud(p):
    dom = list(vanish.subgroup(p, S_))
    subsets = list(combinations(range(S_), R_))  # noqa: F841
    V = vanish.moment_cloud(p, dom, R_).astype(np.int64)
    return dom, subsets, V


def word_of(b, dom, p):
    """Word of a syndrome — vanish.word_from_syndrome (issue #10)."""
    return list(vanish.word_from_syndrome(p, list(dom), R_, [int(x) % p for x in b]))


def profile(b, dom, V, p, label):
    ba = np.array([x % p for x in b], dtype=np.int64)
    cut = int((((V @ ba) % p) == 0).sum())
    w = word_of(ba, dom, p)
    members = vanish.list_decode(p, dom, K_, w, R_)
    Pm = members.astype(np.int64)
    if len(members):
        agree = (Pm == np.array(w, dtype=np.int64)[None, :]).sum(axis=1)
        prof = Counter(agree.tolist())
    else:
        prof = Counter()
    from math import comb
    clique_id = sum(c * comb(a, R_) for a, c in prof.items())
    ok = clique_id == cut
    print(f"  {label:34s} cut={cut:6d}  L={len(members):4d}  "
          f"profile={dict(sorted(prof.items()))}  clique-id "
          f"{'OK' if ok else 'MISMATCH ' + str(clique_id)}")
    return dict(label=label, b=[int(x) for x in ba], cut=cut, L=len(members),
                profile={int(a): int(c) for a, c in prof.items()},
                clique_identity_ok=bool(ok))


def main():
    dom, subsets, V = build_cloud(P)
    results = []
    print(f"p={P}, cloud = {len(subsets)} points in F_p^{M + 1}")

    # controls
    # top cut: e_8 = v  ->  b = (-v, 0,...,0, 1)
    cnt = Counter(V[:, 8].tolist())
    vtop, _ = cnt.most_common(1)[0]
    results.append(profile([-vtop] + [0] * 7 + [1], dom, V, P,
                           f"TOP e_8={vtop} (multiplicative)"))
    results.append(profile([0, 1] + [0] * 7, dom, V, P,
                           "ADDITIVE e_1=0"))
    # e_4 = 0 candidate
    results.append(profile([0, 0, 0, 0, 1, 0, 0, 0, 0], dom, V, P,
                           "e_4(Sbar)=0  (cut 266)"))
    # best (2,6) ratio cut: recompute argmax ratio
    e2, e6 = V[:, 2], V[:, 6]
    nz = e2 != 0
    inv2 = np.array([modinv(x, P) for x in e2[nz]])
    ratios = (e6[nz] * inv2) % P
    rc = Counter(ratios.tolist())
    rho, rmax = rc.most_common(1)[0]
    # cut: e_6 - rho*e_2 = 0  -> b_2 = -rho, b_6 = 1
    b26 = [0, 0, -rho, 0, 0, 0, 1, 0, 0]
    results.append(profile(b26, dom, V, P,
                           f"PAIR e_6 = {rho} * e_2  (cut ~698)"))
    # trivial RANSAC winner reconstruction: subsets avoiding point 0
    # hyperplane through the 6435 subsets S with 0 in S ... complement view:
    # S bar avoiding dom[0]? find by fitting on 8 such moment rows
    rows = [V[i].tolist() for i, s in enumerate(subsets) if 0 in s][:8]
    import random as _r
    from census_cut_families import nullspace_row
    b0 = nullspace_row(rows, P)
    results.append(profile(b0, dom, V, P, "RANSAC-type (distance-1 word?)"))

    # sweep: small combos on even coordinates (0,2,4,6,8)
    print("  --- small-coefficient sweep on even coordinates ---")
    best = []
    coeffs = range(-2, 3)
    for c0, c2, c4, c6, c8 in product(coeffs, repeat=5):
        if not any((c2, c4, c6, c8)):
            continue
        b = np.array([c0, 0, c2, 0, c4, 0, c6, 0, c8], dtype=np.int64) % P
        cut = int((((V @ b) % P) == 0).sum())
        if cut >= 200:
            best.append((cut, [c0, c2, c4, c6, c8]))
    best.sort(reverse=True)
    seen = set()
    top = []
    for cut, cf in best:
        key = tuple(np.sign(cf) * np.array([abs(x) for x in cf]))
        if tuple(cf) in seen:
            continue
        seen.add(tuple(cf))
        top.append((cut, cf))
    print(f"  sweep: {len(best)} combos with cut >= 200; top raw cuts:")
    for cut, cf in top[:8]:
        print(f"    coeffs (c0,c2,c4,c6,c8)={cf}: cut={cut}")
    for cut, cf in top[:4]:
        b = [cf[0], 0, cf[1], 0, cf[2], 0, cf[3], 0, cf[4]]
        results.append(profile(b, dom, V, P, f"SWEEP {cf}"))

    with open("census_family_profiles.json", "w") as f:
        json.dump(results, f, indent=1)
    print("wrote census_family_profiles.json")


if __name__ == "__main__":
    main()
