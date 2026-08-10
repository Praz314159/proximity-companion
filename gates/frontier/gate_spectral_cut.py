"""Round 5 of the graded-rigidity campaign: the spectral face of the
cut (GRADED-RIGIDITY-2026-08-09.md, round 5).

THE INSTRUMENT. G_t(b): vertices = the cut Z(b) (syndrome-consistent
(k+1)-subsets), edges iff |S1 u S2| <= t. Members at agreement >= t
give induced K_{C(t,k+1)} cliques; for t <= k + 2 distinct members'
cliques are non-adjacent (cross-adjacency needs sharing >= 2r - t
> k - 1 points, impossible for distinct codewords), so Cauchy
interlacing gives the SPECTRAL LIST BOUND

    |Lam_t(w)| <= #{ lambda_i(G_t(b)) >= C(t, k+1) - 1 },

EXACT in the no-crossing regime; Weyl-corrected by the cross-part
spectral norm beyond it. The moment ladder tr(A^{2j})/theta^{2j}
bounds the eigenvalue count by closed-walk configuration counts —
the word-free face.

The gate, at (16,7) both primes, word battery: (A) the no-crossing
threshold (no cross-member edges at t <= 9); (B) exactness of the
spectral count at t = 9; (C) validity + slack of the Weyl-corrected
bound at t = 10, 11; (D) the moment ladder j = 1, 2, 3 vs truth;
(E) engine sanity: the cut equals the ownership decomposition
sum C(t_f, 8).
"""

GATE = {
    "labels": ["eng:spectralcut"],
    "notes": "spectral list bound by interlacing on the cut graph; "
             "moment ladder = walk-configuration counts",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_spectral_cut.py",
}

import functools
import time
from collections import Counter
from itertools import combinations
from math import comb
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


def battery(p, s, k):
    top = np.array([int(x) % p for x in vanish.top_word(p, s, k + 1, 0)],
                   dtype=np.int64)
    flip = top.copy()
    flip[0] = (-flip[0]) % p
    flip[s // 2] = (-flip[s // 2]) % p
    spiked = top.copy()
    spiked[0] = (spiked[0] - 4) % p
    spiked[s // 2] = (spiked[s // 2] + 4) % p
    rng = np.random.default_rng(5)
    rand = rng.integers(0, p, s, dtype=np.int64)
    return [("top", top), ("flip", flip), ("spiked", spiked),
            ("rand", rand)]


for p in (65537, 97):
    s, k = 16, 7
    r = k + 1
    dom = [int(x) for x in vanish.subgroup(p, s)]
    print(f"\n=== (16,7), p = {p} ===")
    for name, w in battery(p, s, k):
        wl = [int(v) for v in w]
        # the cut
        Z = [S for S in combinations(range(s), r)
             if dd(p, [dom[i] for i in S], [wl[i] for i in S]) == 0]
        nz = len(Z)
        if nz == 0:
            print(f"  {name}: empty cut — skipped")
            continue
        # ownership decomposition (engine sanity)
        lst8 = np.asarray(vanish.list_decode(p, dom, k, wl, r),
                          dtype=np.int64)
        wv = np.asarray(w, dtype=np.int64)
        t_f = [(m == wv).sum() for m in lst8]
        check(f"{name}: |Z| = {nz} == sum C(t_f, 8) = "
              f"{sum(comb(int(a), r) for a in t_f)} (ownership)",
              nz == sum(comb(int(a), r) for a in t_f))
        # member -> owned vertex indices (for cross-edge testing)
        setidx = {S: i for i, S in enumerate(Z)}
        owner = np.full(nz, -1)
        for mi, m in enumerate(lst8):
            ag = tuple(np.flatnonzero(m == wv).tolist())
            for S in combinations(ag, r):
                owner[setidx[S]] = mi
        Zm = np.zeros((nz, s), dtype=bool)
        for i, S in enumerate(Z):
            Zm[i, list(S)] = True
        inter = Zm.astype(np.int16) @ Zm.astype(np.int16).T
        union = 2 * r - inter
        for t in (9, 10, 11):
            m = comb(t, r)
            theta = m - 1
            A = (union <= t).astype(np.float64)
            np.fill_diagonal(A, 0)
            cross = A * (owner[:, None] != owner[None, :])
            n_cross = int(cross.sum() / 2)
            Ltrue = int((np.asarray(t_f) >= t).sum())
            ev = np.linalg.eigvalsh(A)
            # Weyl correction: ||A_cross|| <= max cross-degree
            delta = float(cross.sum(axis=1).max())
            spec_count = int((ev >= theta - delta - 1e-6).sum())
            mom = {j: float((ev ** (2 * j)).sum()
                            / max(theta - delta, 1) ** (2 * j))
                   for j in (1, 2, 3)}
            tag = (f"{name} t={t}: |Lam|={Ltrue}, spectral count "
                   f"{spec_count} (theta={theta}, cross edges "
                   f"{n_cross}, Delta={delta:.0f}), moments "
                   f"j1/j2/j3 = {mom[1]:.1f}/{mom[2]:.1f}/{mom[3]:.1f}")
            print(f"      {tag}")
            if t <= k + 2:
                check(f"{name} t={t}: NO cross edges in the "
                      f"no-crossing regime", n_cross == 0)
                check(f"{name} t={t}: spectral count EXACT "
                      f"({spec_count} == {Ltrue})",
                      spec_count == Ltrue)
            else:
                check(f"{name} t={t}: Weyl-corrected spectral bound "
                      f"valid ({spec_count} >= {Ltrue})",
                      spec_count >= Ltrue)
            check(f"{name} t={t}: moment ladder valid at j=3 "
                  f"({mom[3]:.1f} >= {Ltrue})", mom[3] >= Ltrue - 1e-9)

print(f"\n{'ALL PASS' if all(checks) else 'FAILURES'} "
      f"({len(checks)} checks, {time.time() - t0:.0f}s)")
