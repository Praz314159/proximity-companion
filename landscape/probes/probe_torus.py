"""Exploration: the continuous (torus) spectrum, properly.

A. Address SUPPORT of the full budget ensemble at 32 (exact):
   per-coordinate ranges, ||m4||_inf histogram, tail masses --
   the support question the degree-bound framing skipped.
B. Depth-resolved |S(theta)|: rational points of denominator
   2^d, d = 1..4, plus offsets (peak widths), plus bulk.
C. The per-slot factorization model gated: |S(theta)| vs the
   product of per-slot factors under the saddle marginals --
   the object the proof manipulates, tested per theta.
D. Support growth at 64 (sampled): ||8 alpha-sum||_inf tails.
"""
import cmath
import math
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, '../..')
from probe_m1_group import alpha_law
from probe_membership import all_skeletons, budget_parities, target_atoms
from probe_saddle import solve as saddle_solve

L = 32
k = L // 4 - 1


def enumerate32():
    al = alpha_law(L)
    a4 = {j: [int(4 * x) for x in al[j]] for j in range(1, L)}
    dist = Counter()
    for sk in all_skeletons(L):
        for pi, eps, t2 in budget_parities(L, *sk):
            n = target_atoms(L, *sk, t2)
            m4 = [0] * k
            for j, cnt in n.items():
                if cnt:
                    row = a4[j % L]
                    for c in range(k):
                        m4[c] += cnt * row[c]
            dist[tuple(m4)] += 1
    return dist, a4


def section_a(dist):
    total = sum(dist.values())
    keys = np.array(list(dist.keys()))
    cnts = np.array(list(dist.values()), dtype=float)
    print("A. support at 32 (m4 = 4*address, full budget ensemble):")
    print(f"   per-coordinate range: min {keys.min(0)}, max {keys.max(0)}")
    linf = np.abs(keys).max(1)
    for th in (4, 8, 12, 16, 20, 24):
        mass = cnts[linf >= th].sum() / total
        supp = (linf >= th).sum()
        print(f"   ||m4||inf >= {th:>2}: mass {mass:.2e}, "
              f"support points {supp}")
    print(f"   max ||m4||inf realized: {linf.max()}; "
          f"support size {len(dist)}")
    return keys, cnts, total


def section_b(keys, cnts, total):
    rng = np.random.default_rng(5)
    def S2(th):
        return abs((cnts * np.exp(2j * np.pi * (keys @ th))).sum())**2
    print("B. depth-resolved |S(theta)|^2 / total^2:")
    for d in (1, 2, 3, 4):
        pts = rng.integers(0, 2 ** d, size=(150, k)) / 2 ** d
        # exclude the origin-like points (all coords 0)
        vals = np.array([S2(p) for p in pts]) / total ** 2
        # widths: offsets at three scales
        offs = {}
        for sd in (0.003, 0.01, 0.03):
            o = np.array([S2(p + rng.normal(0, sd, k))
                          for p in pts[:60]]) / total ** 2
            offs[sd] = o.mean()
        print(f"   depth {d}: at-point mean {vals.mean():.3e} "
              f"max {vals.max():.3e}; near-point means "
              + ", ".join(f"sd={sd}: {v:.3e}" for sd, v in offs.items()))
    bulk = np.array([S2(rng.random(k)) for _ in range(400)]) / total**2
    print(f"   bulk: mean {bulk.mean():.3e} max {bulk.max():.3e} "
          f"(Parseval floor {203282616 / total**2 / len(cnts) * len(cnts):.3e}"
          f" over {len(cnts)} classes -> mean level "
          f"{203282616 / total**2:.3e})")


def section_c(dist, a4, keys, cnts, total):
    # per-slot factor model with saddle marginals
    ly, lz, classes, U, V = saddle_solve(L)
    y, z = math.exp(ly), math.exp(lz)
    rng = np.random.default_rng(9)
    al = alpha_law(L)
    steps = {}
    for e in range(1, L // 2):
        v = math.gcd(e, L)
        x = y * z ** v
        pP = x * x / (1 + x + x * x)
        pH = x / (1 + x + x * x)
        stepP = np.array([-4 * float(q) for q in al[(2 * e) % L]])
        stepH = np.array([-4 * float(q) for q in al[e]])
        steps[e] = (1 - pP - pH, pP, pH, stepP, stepH)
    def S2_exact(th):
        return abs((cnts * np.exp(2j * np.pi * (keys @ th))).sum()) / total
    def model(th):
        out = 1.0
        for e, (pS, pP, pH, sP, sH) in steps.items():
            f = (pS + pP * cmath.exp(2j * math.pi * float(sP @ th))
                 + pH * cmath.exp(2j * math.pi * float(sH @ th)))
            out *= abs(f)
        return out
    print("C. per-slot factorization model (leaf ignored):")
    for name, gen in (("bulk", lambda: rng.random(k)),
                      ("depth2", lambda: rng.integers(0, 4, k) / 4.0),
                      ("depth3", lambda: rng.integers(0, 8, k) / 8.0)):
        le, lm = [], []
        for _ in range(60):
            th = gen()
            se = S2_exact(th)
            sm = model(th)
            if se > 1e-12 and sm > 1e-12:
                le.append(math.log(se))
                lm.append(math.log(sm))
        le, lm = np.array(le), np.array(lm)
        corr = np.corrcoef(le, lm)[0, 1]
        print(f"   {name}: corr(log exact, log model) = {corr:.3f}; "
              f"median log-ratio (exact/model) = "
              f"{np.median(le - lm):+.2f}")


def section_d():
    from probe_n128_sample import dp_layers, pass_combos, sample_pairs
    L64, half, lg = 64, 32, 6
    al = alpha_law(L64)
    A8 = np.array([[int(8 * x) for x in al[j]] for j in range(1, L64)],
                  dtype=np.int64)
    rng = np.random.default_rng(17)
    layers = dp_layers(L64)
    combos = pass_combos(L64, layers)
    n = 2_000_000
    ch, sp, pi = sample_pairs(L64, layers, combos, n, rng)
    isP, isH = ch == 1, ch == 2
    slots = np.arange(1, half)
    T = (2 * (isP * slots).sum(1) + (isH * slots).sum(1)) % L64
    p = isP.sum(1)
    eps = np.where((p + sp + pi) % 2 == 0, 1, -1)
    t2 = np.where(eps == -1, T, (T + half) % L64).astype(np.int64)
    N = np.zeros((n, L64 - 1), dtype=np.int16)
    N[:, half - 1] += (lg - 2) - sp.astype(np.int16)
    N[np.arange(n), t2 - 1] += 1
    for e in range(1, half):
        N[isP[:, e - 1], (2 * e) % L64 - 1] -= 1
        N[isH[:, e - 1], e - 1] -= 1
    m8 = np.rint(N.astype(np.float64) @ A8.astype(np.float64))
    linf = np.abs(m8).max(1) / 8.0
    print("D. support growth at 64 (2e6 sampled budget pairs, "
          "units of the address itself):")
    for th in (1, 2, 3, 4, 6, 8):
        print(f"   ||m||inf >= {th}: mass {np.mean(linf >= th):.2e}")
    print(f"   max ||m||inf sampled: {linf.max():.2f}")


def main():
    dist, a4 = enumerate32()
    keys, cnts, total = section_a(dist)
    section_b(keys, cnts, total)
    section_c(dist, a4, keys, cnts, total)
    section_d()


if __name__ == "__main__":
    main()
