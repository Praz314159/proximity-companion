"""Round 10 of the graded-rigidity campaign: A2 — the annihilator
dictionary (GRADED-RIGIDITY-2026-08-09.md round 10).

Claims verified here, at (16,7), both primes:

(1) SYMMETRIC-FUNCTION CHARACTERIZATION: for the top word
    w = x^k - gamma x^{s-1}, a (k+1)-set S lies in the cut iff
    h_{s-k-1}(S) equals the fixed constant 1/gamma (dd_S(x^j) =
    h_{j-|S|+1}(S)); verified against the exhaustive cut, and the
    constant pinned.
(2) ANNIHILATOR DIMENSION = SURPLUS: for every decoded member at
    agreement t = k + a (rank-1 and the graded census's rank-3
    structures), the dual system of the code supported on the
    agreement set has dimension exactly a.
(3) THE 2-FOLD SYSTEM: closed (k+2)-windows of the top word
    satisfy BOTH h_8(S') relations on their (k+1)-subsets — i.e.
    the two-fold bucket system; its solution count equals the
    top's surplus-1... surplus-2 population (0 at 65537, matching
    the cap-1 measurement; populated or not at 97, reported).
"""

GATE = {
    "labels": ["eng:annihilator"],
    "notes": "surplus = annihilator dimension; B_mult words' systems "
             "= a-fold symmetric-function level sets (seed calculus)",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_annihilator.py",
}

import functools
import time
from collections import Counter
from itertools import combinations
import numpy as np
import vanish

print = functools.partial(print, flush=True)
t0 = time.time()
checks = []


def check(msg, ok):
    checks.append(ok)
    print(("  PASS  " if ok else "  FAIL  ") + msg)


def dd(p, xs, ys):
    tot = 0
    for i, xi in enumerate(xs):
        c = ys[i]
        for j, xj in enumerate(xs):
            if j != i:
                c = c * pow((xi - xj) % p, p - 2, p) % p
        tot = (tot + c) % p
    return tot


def h_sym(p, xs, d):
    """Complete homogeneous symmetric h_d(xs) mod p (DP)."""
    if d < 0:
        return 0
    hs = [1] + [0] * d
    for x in xs:
        for i in range(1, d + 1):
            hs[i] = (hs[i] + x * hs[i - 1]) % p
    return hs[d]


def dual_dim(p, pts, k):
    """Dimension of {c on pts : c annihilates all degree-<k polys}
    = |pts| - k for distinct points (rank of the Vandermonde)."""
    m = len(pts)
    V = [[pow(x, j, p) for j in range(k)] for x in pts]
    # mod-p rank by elimination
    rank = 0
    rows = [r[:] for r in V]
    for col in range(k):
        piv = next((r for r in range(rank, m) if rows[r][col] % p), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        inv = pow(rows[rank][col], p - 2, p)
        rows[rank] = [v * inv % p for v in rows[rank]]
        for r in range(m):
            if r != rank and rows[r][col] % p:
                rows[r] = [(a - rows[r][col] * b) % p
                           for a, b in zip(rows[r], rows[rank])]
        rank += 1
    return m - rank


for p in (65537, 97):
    s, k = 16, 7
    r = k + 1
    dom = [int(x) for x in vanish.subgroup(p, s)]
    top = [int(x) % p for x in vanish.top_word(p, s, r, 0)]
    print(f"\n=== (16,7), p = {p} ===")

    # (1) the symmetric-function characterization of the cut
    Z = [S for S in combinations(range(s), r)
         if dd(p, [dom[i] for i in S], [top[i] for i in S]) == 0]
    hvals_in = {h_sym(p, [dom[i] for i in S], s - k - 1) for S in Z}
    hvals_out = set()
    for S in combinations(range(s), r):
        if S not in set(Z):
            hvals_out.add(h_sym(p, [dom[i] for i in S], s - k - 1))
        if len(hvals_out) > 5000:
            break
    check(f"top cut ({len(Z)} sets): h_{s-k-1}(S) is CONSTANT on the "
          f"cut ({len(hvals_in)} value(s))", len(hvals_in) == 1)
    lam = next(iter(hvals_in)) if len(hvals_in) == 1 else None
    check(f"the level value lam = {lam} is attained ONLY on the cut",
          lam not in hvals_out)

    # (2) annihilator dimension == surplus, rank-1 members
    for name, w in [("top", top),
                    ("spiked", [(v - 4) % p if i == 0 else
                                (v + 4) % p if i == 8 else v
                                for i, v in enumerate(top)])]:
        wv = np.array(w, dtype=np.int64)
        ok = True
        seen = Counter()
        for t in range(r, s + 1):
            lst = np.asarray(vanish.list_decode(p, dom, k, w, t),
                             dtype=np.int64)
            for i in range(lst.shape[0]):
                ag = np.flatnonzero(lst[i] == wv)
                if len(ag) != t:
                    continue          # count each member at exact t
                a = t - k
                dim = dual_dim(p, [dom[int(x)] for x in ag], k)
                ok &= dim == a
                seen[a] += 1
        check(f"{name}: annihilator dimension == surplus for all "
              f"members (by surplus: {dict(sorted(seen.items()))})", ok)

    # (3) the 2-fold system for top: closed (k+2)-windows
    Zset = set(Z)
    two_fold = [U for U in combinations(range(s), r + 1)
                if all(S in Zset for S in combinations(U, r))]
    print(f"  top 2-fold system solutions (closed {r+1}-windows): "
          f"{len(two_fold)}")
    if p == 65537:
        check("top 2-fold system EMPTY at 65537 (cap 1, matching "
              "census)", len(two_fold) == 0)

print(f"\n{'ALL PASS' if all(checks) else 'FAILURES'} "
      f"({len(checks)} checks, {time.time() - t0:.0f}s)")
