"""The hyperplane zoo — first census of syndrome cuts beyond the two known
families.

Setting: s=16, r=8, k=7 (the 810 cell). Every word mod code = a hyperplane
b in the moment space; its q=1 vanishing family is the cut
    Z(b) = { S in C(mu_16, 8) : <b, (1, e_1(Sbar), ..., e_8(Sbar))> = 0 }.
Known rich cuts: coordinate j=1 (additive bucket, 70 structural) and
coordinate j=8 (top/multiplicative bucket, 810, mu_s-valued).

Questions:
  A. Coordinate cuts j=1..8: max incidence per coordinate, per prime
     (finds any further single-coordinate families; shows accident jumps).
  B. Two-coordinate homogeneous cuts {b_i e_i + b_j e_j = 0}: max over all
     pairs via ratio multiplicity (finds mixed families).
  C. RANSAC probe of ALL hyperplanes: sample 8 cloud points, take their
     spanned hyperplane, count incidences. Rich hyperplanes are sampled
     with probability ~ (count choose 8) -- heavily biased toward exactly
     the objects we want to discover.

Primes: 65537 (clean), 257 (clean, small), 97 (worst s=16 accident prime).
Output: hyperplane_zoo.json + console summary.
"""
import json
import random
from collections import Counter
from itertools import combinations

import numpy as np
import vanish

S_, R_ = 16, 8
M = S_ - R_  # complement size = moment dimension


def e_vec(vals, p):
    """(e_0=1, e_1, ..., e_m) of vals, mod p — vanish.e_syms (issue #11)."""
    return [int(x) for x in vanish.e_syms(p, [list(vals)])[0]]


def modinv(a, p):
    return pow(int(a) % p, p - 2, p)


def nullspace_row(Amat, p):
    """One nonzero nullspace vector mod p, or None — vanish.nullspace_mod."""
    ns = vanish.nullspace_mod([list(map(int, r)) for r in Amat], p)
    return [int(x) for x in ns[0]] if ns else None


def _nullspace_row_local_unused(Amat, p):
    """(superseded by the vanish binding; kept for reference)"""
    A = [row[:] for row in Amat]
    ncols = len(A[0])
    pivots, rr = [], 0
    for c in range(ncols):
        piv = next((i for i in range(rr, len(A)) if A[i][c] % p), None)
        if piv is None:
            continue
        A[rr], A[piv] = A[piv], A[rr]
        inv = modinv(A[rr][c], p)
        A[rr] = [v * inv % p for v in A[rr]]
        for i in range(len(A)):
            if i != rr and A[i][c]:
                f = A[i][c]
                A[i] = [(A[i][j] - f * A[rr][j]) % p for j in range(ncols)]
        pivots.append(c)
        rr += 1
    free = [c for c in range(ncols) if c not in pivots]
    if not free:
        return None
    fc = free[0]
    v = [0] * ncols
    v[fc] = 1
    for ri, pc in enumerate(pivots):
        v[pc] = (-A[ri][fc]) % p
    return v


def census(p, ransac_iters=4000, seed=0):
    dom = list(vanish.subgroup(p, S_))
    subsets = list(combinations(range(S_), R_))
    # moment cloud from the library kernel (lex order matches combinations)
    V = vanish.moment_cloud(p, dom, R_).astype(np.int64)
    top_class = np.array([sum(S) % S_ for S in subsets], dtype=np.int64)
    out = {"p": p}

    # ---- A: coordinate cuts --------------------------------------------
    coord = {}
    for j in range(1, M + 1):
        cnt = Counter(V[:, j].tolist())
        val, mx = cnt.most_common(1)[0]
        coord[j] = {"max": int(mx), "argval": int(val),
                    "zero": int(cnt.get(0, 0)),
                    "distinct": len(cnt)}
    out["coordinate_cuts"] = coord

    # ---- B: two-coordinate homogeneous cuts ----------------------------
    pair = {}
    for i, j in combinations(range(1, M + 1), 2):
        ei, ej = V[:, i], V[:, j]
        both0 = int(((ei == 0) & (ej == 0)).sum())
        nz = ei != 0
        ratios = (ej[nz] * np.array([modinv(x, p) for x in ei[nz]])) % p
        c = Counter(ratios.tolist())
        mx = (c.most_common(1)[0][1] if c else 0) + both0
        # also the pure ej-axis cut restricted (ei=0 plane) is coordinate-ish
        pair[f"{i},{j}"] = int(mx)
    best_pair = max(pair.items(), key=lambda kv: kv[1])
    out["pair_cuts_best"] = {"pair": best_pair[0], "max": best_pair[1]}
    out["pair_cuts"] = pair

    # ---- C: RANSAC over spanned hyperplanes ----------------------------
    rng = random.Random(seed)
    counts, best = [], (0, None)
    n = len(subsets)
    for _ in range(ransac_iters):
        rows = [V[rng.randrange(n)].tolist() for _ in range(M)]
        b = nullspace_row(rows, p)
        if b is None:
            continue
        ba = np.array(b, dtype=np.int64)
        cnt = int((((V @ ba) % p) == 0).sum())
        counts.append(cnt)
        if cnt > best[0]:
            best = (cnt, b)
    counts.sort()
    # is the best hyperplane one of the known families?
    bb = best[1]
    support = [j for j in range(M + 1) if bb[j] % p] if bb else []
    out["ransac"] = {
        "iters": ransac_iters, "max": best[0], "best_b_support": support,
        "best_b": bb,
        "top10": counts[-10:], "median": counts[len(counts) // 2] if counts else 0,
    }
    # check whether best coincides with a top-class (multiplicative) cut
    if bb:
        hit = np.array([i for i in range(n)
                        if int(np.dot(V[i], bb)) % p == 0])
        cls = Counter(top_class[hit].tolist())
        out["ransac"]["best_cut_topclass_profile"] = \
            dict(sorted(cls.items(), key=lambda kv: -kv[1])[:4])
    return out


if __name__ == "__main__":
    results = []
    for p, iters in [(65537, 4000), (257, 4000), (97, 2500)]:
        print(f"=== p = {p} ===")
        res = census(p, ransac_iters=iters)
        results.append(res)
        cc = res["coordinate_cuts"]
        print("  coordinate cuts (j: max@val, zero-count):")
        for j in range(1, M + 1):
            print(f"    e_{j}(Sbar): max={cc[j]['max']} at v={cc[j]['argval']}"
                  f"  (v=0: {cc[j]['zero']}, distinct vals {cc[j]['distinct']})")
        print(f"  best 2-coord cut: pair ({res['pair_cuts_best']['pair']})"
              f" -> {res['pair_cuts_best']['max']}")
        r = res["ransac"]
        print(f"  RANSAC {r['iters']}: max={r['max']} (b support {r['best_b_support']}),"
              f" top10={r['top10']}, median={r['median']}")
        if "best_cut_topclass_profile" in r:
            print(f"    best-cut GS-class profile: {r['best_cut_topclass_profile']}")
    with open("hyperplane_zoo.json", "w") as f:
        json.dump(results, f, indent=1)
    print("wrote hyperplane_zoo.json")
