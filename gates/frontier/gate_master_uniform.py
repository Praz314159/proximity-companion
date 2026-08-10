"""Gate: uniform char-0 emptiness of the master class — the
pairing-type theorem (ch6 rewrite, 2026-08-10).

THEOREM (rig:uniform). For every two-power s, no pair-free 6-subset
S of mu_s \\ {+-1} satisfies e1(S) + e3(S) + e5(S) = 0 in
characteristic zero.  Consequently (rig:ladder) every a-fold master
class is empty, at every two-power level.

PROOF STRUCTURE VERIFIED HERE:
(1) [mathematics, in the manuscript] antipodal-pairing lemma: in
    Z[zeta_{2^m}] every vanishing sum of roots of unity pairs as
    eta + (-eta); hence A(S) = 0 iff the 32-monomial exponent
    multiset is invariant under +s/2 iff a perfect antipodal
    matching of the monomial indices exists.  Each matched pair
    imposes an integer relation w.a = h (h = s/2), w independent
    of s.  All-even exponent classes descend a level (fold), base
    s = 8 vacuous.
(2) [this gate, leg A] the finite type analysis: over the 77
    odd-containing residue classes of a mod 4 (h = 0 mod 4 for
    s >= 8), every DFS branch of every matching type is refuted by
    a sound mechanism:
      (C) an exact integer left-kernel vector with odd sum
          (0 = h), or
      (F) a forbidden form phi in {e_i, e_i - e_j} forced into
          {0, h} for every m: phi Z_(2)-derivable from the
          relations (j0), or 2 phi derivable with even coefficient
          sum (j1).
    ZERO surviving types  =>  the theorem, uniformly in s.
(3) [leg B] independent exact confirmations: direct enumeration in
    Z[zeta_s] at s = 16 (448 configs) and s = 32 (320,320): zero
    masters.
(4) [leg C] positive control: with the pair-freeness targets
    removed from PHI, survivors appear immediately (the trivial
    antipodally-paired family) — the machinery detects genuine
    solution families when they exist.
"""

GATE = {
    "labels": ["rig:uniform", "rig:ladder", "rig:forced"],
    "notes": "master class char-0 empty at EVERY two-power level: "
             "antipodal pairing + fold descent + finite pairing-type "
             "analysis (77 classes, 0 survivors); replaces per-level "
             "unanimity as the proof of record",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": [],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_master_uniform.py",
}



import time
from itertools import combinations, combinations_with_replacement

t0 = time.time()

IDX = list(range(6))
items = []
for i in IDX:
    v = [0] * 6
    v[i] = 1
    items.append(('1', i, tuple(v)))
for T in combinations(IDX, 3):
    v = [0] * 6
    for t in T:
        v[t] = 1
    items.append(('3', T, tuple(v)))
for i in IDX:
    v = [1] * 6
    v[i] = 0
    items.append(('5', i, tuple(v)))
N = len(items)

PHI = []
for i in IDX:
    v = [0] * 6
    v[i] = 1
    PHI.append(tuple(v))
for i, j in combinations(IDX, 2):
    v = [0] * 6
    v[i], v[j] = 1, -1
    PHI.append(tuple(v))


def v2(x):
    if x == 0:
        return 10 ** 9
    k = 0
    while x % 2 == 0:
        x //= 2
        k += 1
    return k


def diagonalize(A):
    """A: r x c integer matrix (list of lists).  Returns (U, D, V,
    rank) with U A V = D, U (r x r), V (c x c) unimodular, D diagonal
    (no divisibility normalization needed for our tests)."""
    r, c = len(A), len(A[0])
    D = [row[:] for row in A]
    U = [[int(i == j) for j in range(r)] for i in range(r)]
    V = [[int(i == j) for j in range(c)] for i in range(c)]
    k = 0
    while k < min(r, c):
        # find pivot with minimal |value| in D[k:][k:]
        piv = None
        best = None
        for i in range(k, r):
            for j in range(k, c):
                if D[i][j] and (best is None or abs(D[i][j]) < best):
                    piv, best = (i, j), abs(D[i][j])
        if piv is None:
            break
        pi, pj = piv
        if pi != k:
            D[k], D[pi] = D[pi], D[k]
            U[k], U[pi] = U[pi], U[k]
        if pj != k:
            for row in D:
                row[k], row[pj] = row[pj], row[k]
            for row in V:
                row[k], row[pj] = row[pj], row[k]
        again = False
        for i in range(k + 1, r):
            if D[i][k]:
                q = D[i][k] // D[k][k]
                if q:
                    for j in range(c):
                        D[i][j] -= q * D[k][j]
                    for j in range(r):
                        U[i][j] -= q * U[k][j]
                if D[i][k]:
                    again = True
        for j in range(k + 1, c):
            if D[k][j]:
                q = D[k][j] // D[k][k]
                if q:
                    for i in range(r):
                        D[i][j] -= q * D[i][k]
                    for i in range(c):
                        V[i][j] -= q * V[i][k]
                if D[k][j]:
                    again = True
        if again:
            continue
        # check the rest of row k / col k are zero
        if any(D[k][j] for j in range(k + 1, c)) or \
           any(D[i][k] for i in range(k + 1, r)):
            continue
        k += 1
    rank = sum(1 for i in range(min(r, c)) if D[i][i])
    return U, D, V, rank


class Node:
    """Per-node decomposition of A = W^T (6 x t)."""
    def __init__(self, rows):
        self.t = len(rows)
        A = [[rows[j][i] for j in range(self.t)] for i in range(6)]
        self.U, self.D, self.V, self.rank = diagonalize(A)

    def solve_parity(self, phi, extra_v2=0):
        """Solvability of W^T n = 2^{extra_v2} phi over Z_(2) and, if
        solvable, parity of sum(n).  Returns (solvable, parity)."""
        r = 6
        Uphi = [sum(self.U[i][j] * phi[j] for j in range(r))
                for i in range(r)]
        # zero rows beyond rank must vanish exactly
        for i in range(self.rank, r):
            if Uphi[i] != 0:
                return (False, 0)
        y_par = [0] * self.t
        for i in range(self.rank):
            d = self.D[i][i]
            vd, vu = v2(d), v2(Uphi[i]) + extra_v2
            if vu < vd:
                return (False, 0)
            y_par[i] = 1 if (vu == vd and Uphi[i] != 0) else 0
        # n = V y ; parity of sum(n) = sum over columns of V . y mod 2
        par = 0
        for i in range(self.t):
            if y_par[i]:
                par ^= sum(self.V[j][i] for j in range(self.t)) % 2
        return (True, par)

    def contradiction(self):
        """Left-kernel vector of W (= kernel of n -> W^T n) with odd
        sum: columns of V beyond rank."""
        for i in range(self.rank, self.t):
            if sum(self.V[j][i] for j in range(self.t)) % 2 == 1:
                return True
        return False

    def forced(self, phi):
        s0, _ = self.solve_parity(phi, 0)
        if s0:
            return True          # phi.a = sigma h in {0, h}
        s1, par = self.solve_parity(phi, 1)
        if s1 and par == 0:
            return True          # 2 phi.a = (even) h => phi.a in {0,h}
        return False


def check_rows(rows):
    """None if consistent so far; else a verdict string."""
    nd = Node(rows)
    if nd.contradiction():
        return 'C'
    for phi in PHI:
        if nd.forced(phi):
            return 'F'
    return None


class Search:
    def __init__(self, rho):
        self.rho = rho
        self.ok = [[False] * N for _ in range(N)]
        for u in range(N):
            for v in range(u + 1, N):
                w = tuple(a - b for a, b in zip(items[u][2],
                                               items[v][2]))
                if not any(w):
                    continue
                if sum(wi * ri for wi, ri in zip(w, rho)) % 4 == 0:
                    self.ok[u][v] = self.ok[v][u] = True
        self.survivors = []
        self.nodes = 0
        self.mech = {'C': 0, 'F': 0}
        self.abort = False
        self.limit = None

    def run(self, limit_nodes=None):
        self.limit = limit_nodes
        self._dfs([], [], set())
        return self.survivors

    def _dfs(self, matched_pairs, rows, used):
        if self.abort:
            return
        self.nodes += 1
        if self.limit and self.nodes > self.limit:
            self.abort = True
            return
        free = [u for u in range(N) if u not in used]
        if not free:
            self.survivors.append((list(matched_pairs), list(rows)))
            return
        best_u, best_ps = None, None
        for u in free:
            ps = [v for v in free if v != u and self.ok[u][v]]
            if best_ps is None or len(ps) < len(best_ps):
                best_u, best_ps = u, ps
            if not ps:
                return           # dead end
        u = best_u
        for v in best_ps:
            w = tuple(x - y for x, y in zip(items[u][2], items[v][2]))
            rows.append(w)
            verdict = check_rows(rows)
            if verdict is None:
                matched_pairs.append((u, v))
                used.add(u)
                used.add(v)
                self._dfs(matched_pairs, rows, used)
                used.discard(u)
                used.discard(v)
                matched_pairs.pop()
            else:
                self.mech[verdict] += 1
            rows.pop()
            if self.abort:
                return



# ---------------------------------------------------------------- legs
import numpy as np
from itertools import product

checks = []


def check(msg, ok):
    checks.append(ok)
    print(("  PASS  " if ok else "  FAIL  ") + msg, flush=True)


def leg_A():
    roots = [r for r in combinations_with_replacement(range(4), 6)
             if any(x % 2 for x in r)]
    total_surv, worst, total_nodes = 0, 0, 0
    for rho in roots:
        s = Search(rho)
        s.run()
        total_surv += len(s.survivors)
        worst = max(worst, s.nodes)
        total_nodes += s.nodes
    check(f"leg A: pairing-type sweep over {len(roots)} classes "
          f"({total_nodes} nodes, worst {worst}): survivors == 0",
          total_surv == 0 and len(roots) == 77)


def leg_B():
    for s_lvl, expect_cfgs in ((16, 448), (32, 320320)):
        half = s_lvl // 2
        def unit(j):
            v = np.zeros(half, dtype=object)
            j %= s_lvl
            if j < half:
                v[j] = 1
            else:
                v[j - half] = -1
            return v
        def mul(a, b):
            c = np.convolve(a, b)
            out = c[:half].copy()
            for k in range(half, len(c)):
                out[k - half] -= c[k]
            return out
        count, sols = 0, 0
        for cls in combinations(range(1, half), 6):
            for signs in product((0, 1), repeat=6):
                exps = [c + half * e for c, e in zip(cls, signs)]
                xs = [unit(j) for j in exps]
                e = [np.zeros(half, dtype=object) for _ in range(7)]
                e[0][0] = 1
                for x in xs:
                    for d in range(6, 0, -1):
                        e[d] = e[d] + mul(e[d - 1], x)
                A = e[1] + e[3] + e[5]
                count += 1
                if not A.any():
                    sols += 1
        check(f"leg B: exact Z[zeta_{s_lvl}] enumeration "
              f"({count} pair-free 6-subsets): masters == 0",
              count == expect_cfgs and sols == 0)


def leg_C():
    global PHI
    saved = PHI
    PHI = PHI[:6]          # drop pair-freeness/distinctness targets
    s = Search((1, 1, 1, 1, 1, 1))
    s.run(limit_nodes=3000)
    PHI = saved
    check("leg C: positive control (pair-freeness dropped) finds "
          f"survivors ({len(s.survivors)} in 3000 nodes)",
          len(s.survivors) > 0)


t_start = time.time()
leg_C()
leg_B()
leg_A()
print(f"\n{'ALL PASS' if all(checks) else 'FAILURES'} "
      f"({len(checks)} checks, {time.time() - t_start:.0f}s)")
