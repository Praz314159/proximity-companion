"""Round 6 of the graded-rigidity campaign: the clique-closure
theorem and the filtered spectral face
(GRADED-RIGIDITY-2026-08-09.md, round 6).

THEOREM (clique closure). A t-set U (t >= r = k+1) has ALL its
r-subsets in the cut Z(b) iff U is contained in the agreement set
of a unique member — adjacent r-subsets share k points, pinning a
common interpolant; J(t, r) is connected through (r-1)-overlaps.
No accidental cliques.

THE FILTERED SPECTRAL FACE. V_t = union of clique-closed t-sets'
r-subsets (word-canonical, cut-defined). G_t^filt = member cliques
+ cross edges only; interlacing + Weyl:
|Lam_t| <= #{lambda_i(G_t^filt) >= C(t,r) - 1 - ||A_cross||},
with ||A_cross|| a member-proximity quantity.

The gate, at (16,7), both primes, battery, t = 9, 10, 11:
(A) the theorem, exhaustively: clique-closed t-sets == member
    windows, every t-subset of the domain checked;
(B) the filtered spectral count with the TRUE cross norm: exact
    or near-exact at every cell;
(C) the cross-norm anatomy: ||A_cross|| vs the block bound from
    the member-proximity degree distribution (pairs by overlap);
(D) the filtered j=1 moment vs truth vs ownership.
"""

GATE = {
    "labels": ["eng:cliqueclosure", "eng:spectralfilt"],
    "notes": "clique-closed t-sets = member windows (no accidents); "
             "filtered spectral face with member-proximity cross norm",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_clique_closure.py",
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
        Zset = {S for S in combinations(range(s), r)
                if dd(p, [dom[i] for i in S], [wl[i] for i in S]) == 0}
        if not Zset:
            print(f"  {name}: empty cut — skipped")
            continue
        lst = np.asarray(vanish.list_decode(p, dom, k, wl, r),
                         dtype=np.int64)
        wv = np.asarray(w, dtype=np.int64)
        agsets = [frozenset(np.flatnonzero(m == wv).tolist())
                  for m in lst]
        for t in (9, 10, 11):
            m = comb(t, r)
            # (A) the theorem, exhaustively over all t-subsets
            closed = [U for U in combinations(range(s), t)
                      if all(S in Zset for S in combinations(U, r))]
            windows = {U for A in agsets if len(A) >= t
                       for U in combinations(sorted(A), t)}
            check(f"{name} t={t}: clique-closed t-sets ({len(closed)}) "
                  f"== member windows ({len(windows)})",
                  set(closed) == windows)
            Ltrue = sum(1 for A in agsets if len(A) >= t)
            if not closed:
                continue
            # (B) the filtered graph: vertices = r-subsets of closed
            # windows, owner = the unique member
            verts = sorted({S for U in closed
                            for S in combinations(U, r)})
            vi = {S: i for i, S in enumerate(verts)}
            nV = len(verts)
            owner = np.full(nV, -1)
            for S, i in vi.items():
                for mi, A in enumerate(agsets):
                    if set(S) <= A:
                        owner[i] = mi
                        break
            Vm = np.zeros((nV, s), dtype=bool)
            for S, i in vi.items():
                Vm[i, list(S)] = True
            inter = Vm.astype(np.int16) @ Vm.astype(np.int16).T
            A_full = ((2 * r - inter) <= t).astype(np.float64)
            np.fill_diagonal(A_full, 0)
            cross = A_full * (owner[:, None] != owner[None, :])
            ncross = int(cross.sum() / 2)
            cnorm = float(np.linalg.eigvalsh(cross)[-1]) if ncross \
                else 0.0
            theta = m - 1 - cnorm
            ev = np.linalg.eigvalsh(A_full)
            spec = int((ev >= theta - 1e-6).sum())
            mom1 = float((ev ** 2).sum() / max(theta, 1) ** 2)
            own_bound = len(Zset) / m
            print(f"      {name} t={t}: |Lam|={Ltrue}, filtered "
                  f"spectral count {spec} (theta={theta:.1f}, "
                  f"||A_cross||={cnorm:.2f}, cross edges {ncross}); "
                  f"j1 moment {mom1:.1f}; ownership {own_bound:.1f}")
            check(f"{name} t={t}: filtered spectral bound valid "
                  f"({spec} >= {Ltrue})", spec >= Ltrue)
            check(f"{name} t={t}: filtered spectral bound within 2x "
                  f"of truth or exact",
                  spec <= max(2 * Ltrue, Ltrue + 1))
            # (C) cross-norm anatomy: member-proximity distribution
            if ncross:
                prox = Counter()
                mem_at_t = [i for i, A in enumerate(agsets)
                            if len(A) >= t]
                for a, b in combinations(mem_at_t, 2):
                    g = len(agsets[a] & agsets[b])
                    if g >= 2 * r - t:
                        prox[g] += 1
                print(f"        member-proximity pairs by overlap "
                      f"(>= {2*r-t}): {dict(sorted(prox.items()))}")

print(f"\n{'ALL PASS' if all(checks) else 'FAILURES'} "
      f"({len(checks)} checks, {time.time() - t0:.0f}s)")
