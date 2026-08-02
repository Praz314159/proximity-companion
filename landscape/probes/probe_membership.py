"""Probe: the membership layer, operationalized (the gate of the
G1-as-computation ladder).

For every budget-passing skeleton (P, H, sigma) and passing parity:
the target C_pi = (L/4)(1 + eps zeta^T)/R0 is a unit (budget = all
valuations cancel); compute its lattice ADDRESS m in the canonical
fold-unit basis via the atom log-embedding (exact atom exponent
vector; float solve against the certified-rank log matrix;
integrality gate), test the BOX B(H), and for hits reconstruct the
<= 2^(a+1) candidate side vectors and exact-verify in Z[zeta_L].

Validation: predicted-solvable set must EQUAL the measured solvable
set (55 at L=16, 9156 at L=32). Then: distributions of m relative
to the box -- the raw material of the membership-density law.
"""
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations, product

import numpy as np

sys.path.insert(0, '../..')
import vanish  # noqa: E402

P0 = 2130706433


def exact_solution(L, E):
    lhs = vanish.Cyclo.monomial(L, 0).add(
        vanish.Cyclo.monomial(L, sum(E) % L))
    lhs = vanish.Cyclo([(L // 4) * c for c in lhs.coeffs()])
    return lhs == vanish.Cyclo.prod_one_minus(L, E)


def solutions(L):
    if L <= 16:
        return [list(E) for E in combinations(range(1, L), L // 2)
                if exact_solution(L, list(E))]
    dom = vanish.subgroup(P0, L)
    out = []
    for c in range(L):
        tgt = (L // 4) * (1 + dom[c]) % P0
        out.extend(vanish.valuemap_fiber_members(
            P0, L, list(range(1, L // 2)), list(range(L // 2, L)),
            L // 2, c, 1, tgt, 10**6))
    return out


def skeleton_key(L, E):
    s, half = set(E), L // 2
    pairs, halves = [], []
    for e in range(1, half):
        lo, hi = e in s, (e + half) in s
        if lo and hi:
            pairs.append(e)
        elif lo or hi:
            halves.append(e)
    return (tuple(pairs), tuple(halves), int(half in s))


def all_skeletons(L):
    half = L // 2
    slots = list(range(1, half))
    for sp in (0, 1):
        for p in range(0, half // 2 + 1):
            hsize = half - 2 * p - sp
            if hsize < 0:
                continue
            for P_ in combinations(slots, p):
                rest = [e for e in slots if e not in P_]
                if hsize > len(rest):
                    continue
                for H_ in combinations(rest, hsize):
                    yield (P_, H_, sp)


def v_of(L, e):
    e %= L
    return None if e == 0 else L // (L // math.gcd(e, L))


def budget_parities(L, p_, h_, sp):
    half = L // 2
    vr = sum(v_of(L, e) + v_of(L, e + half) for e in p_) \
        + sum(v_of(L, e) for e in h_) + (half if sp else 0)
    vl4 = half * (int(math.log2(L)) - 2)
    T = (2 * sum(p_) + sum(h_)) % L
    out = []
    for pi in (0, 1):
        eps = (-1) ** (len(p_) + sp + pi)
        t2 = T if eps == -1 else (T + half) % L
        if t2 % L == 0:
            continue
        if vl4 + v_of(L, t2) == vr:
            out.append((pi, eps, t2))
    return out


class AddressMachine:
    """Log-embedding address extraction at level L."""

    def __init__(self, L):
        self.L = L
        self.k = L // 4 - 1
        ms = [m for m in range(1, L // 2) if m % 2 == 1][:self.k]
        self.atom_logs = {}
        for j in range(1, L):
            self.atom_logs[j] = np.array(
                [math.log(2 * abs(math.sin(math.pi * m * j / L)))
                 for m in ms])
        # fold-unit log matrix (canonical basis u_1..u_k)
        cols = []
        for c in range(1, self.k + 1):
            cols.append(self.atom_logs[(c + L // 2) % L]
                        - self.atom_logs[c])
        self.M = np.stack(cols, axis=1)
        self.pinv = np.linalg.pinv(self.M)

    def address(self, atom_exps):
        """m-vector of prod (1-zeta^j)^{n_j} (must be a unit)."""
        logC = np.zeros(self.k)
        for j, n in atom_exps.items():
            if n:
                logC += n * self.atom_logs[j % self.L]
        m = self.pinv @ logC
        if np.linalg.norm(self.M @ m - logC) > 1e-7:
            return None
        mi = np.rint(m)
        if np.max(np.abs(m - mi)) > 1e-5:
            return None
        return tuple(int(x) for x in mi)


def target_atoms(L, p_, h_, sp, t2):
    """Atom exponent vector of C = (L/4)(1 - zeta^{t2}) / R0."""
    n = Counter()
    n[L // 2] += int(math.log2(L)) - 2   # L/4 = 2^{..}, 2 = atom L/2
    n[t2] += 1
    if sp:
        n[L // 2] -= 1
    for e in p_:
        n[(2 * e) % L] -= 1
    for e in h_:
        n[e] -= 1
    return n


def box_ranges(L, h_):
    half, quarter = L // 2, L // 4
    hs = set(h_)
    rng = {}
    for c in range(1, quarter):
        lo = -1 if (half - c) in hs else 0
        hi = 1 if c in hs else 0
        rng[c] = (lo, hi)
    return rng


def realizations(L, p_, h_, sp, m, pi):
    """Side vectors realizing address m with parity pi; yield the
    full subset for exact verification."""
    half, quarter = L // 2, L // 4
    hs = list(h_)
    # forced/free assignment per canonical index
    choices = []   # list of lists of dicts slot->side
    used = set()
    for c in range(1, quarter):
        inc, incc = c in h_, (half - c) in h_
        if not inc and not incc:
            if m[c - 1] != 0:
                return
            continue
        opts = []
        for xc in ((0, 1) if inc else (None,)):
            for xcc in ((0, 1) if incc else (None,)):
                tot = (xc or 0) - (xcc or 0)
                if tot == m[c - 1]:
                    d = {}
                    if inc:
                        d[c] = xc
                    if incc:
                        d[half - c] = xcc
                    opts.append(d)
        if not opts:
            return
        choices.append(opts)
        used.add(c)
        used.add(half - c)
    tors = [q for q in (quarter,) if q in h_]
    for combo in product(*choices):
        base = {}
        for d in combo:
            base.update(d)
        for xt in ((0, 1) if tors else (0,)):
            sides = dict(base)
            if tors:
                sides[quarter] = xt
            if sum(sides.values()) % 2 != pi:
                continue
            E = []
            for e in p_:
                E += [e, e + half]
            for e in h_:
                E.append(e + half * sides[e])
            if sp:
                E.append(half)
            yield sorted(E)


def run_level(L):
    sols = solutions(L)
    measured = set(skeleton_key(L, E) for E in sols)
    am = AddressMachine(L)
    predicted = set()
    addr_stats = defaultdict(Counter)
    nonintegral = 0
    n_budget = 0
    for sk in all_skeletons(L):
        p_, h_, sp = sk
        bps = budget_parities(L, p_, h_, sp)
        if not bps:
            continue
        n_budget += 1
        rng = box_ranges(L, h_)
        for pi, eps, t2 in bps:
            n = target_atoms(L, p_, h_, sp, t2)
            m = am.address(n)
            if m is None:
                nonintegral += 1
                continue
            inbox = all(rng[c][0] <= m[c - 1] <= rng[c][1]
                        for c in rng)
            addr_stats[(len(p_), sp)][
                (max(abs(x) for x in m) if m else 0, inbox)] += 1
            if not inbox:
                continue
            for E in realizations(L, p_, h_, sp, m, pi):
                if exact_solution(L, E):
                    predicted.add(sk)
                    break
            if sk in predicted:
                break
    ok = predicted == measured
    print(f"L={L}: budget-passing {n_budget}, nonintegral "
          f"{nonintegral}, predicted {len(predicted)}, measured "
          f"{len(measured)}, EXACT MATCH: {ok}")
    return ok, addr_stats


def main():
    for L in (16, 32):
        ok, stats = run_level(L)
        print(f"  address stats by (p, sigma): "
              f"(maxnorm, inbox) -> count")
        for key in sorted(stats):
            print(f"  {key}: {dict(sorted(stats[key].items()))}")


if __name__ == "__main__":
    main()
