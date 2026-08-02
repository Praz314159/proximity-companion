"""Nondegenerate-mass estimate — the ratio-plane census.

Reformulation (exact): for supp(b) = {i,j,l}, restrict to nondegenerate S
(all three coordinates nonzero) and map  pi(S) = (u,v) = (e_j/e_i, e_l/e_i).
A trinomial word is the line  gamma + alpha u + beta v = 0  (alpha = b_j/b_i
etc. up to twist), and the nondegenerate part of |Z(b)| equals the
pulled-back mass of ONE line (twist symmetry makes all 16 twisted lines
equal-mass).  The Reduced Lemma's last estimate is therefore:

    max over lines of (fiber mass on the line)  <=  810 - degenerate terms.

Census:
  1. bi-ratio fibers: for each of the 56 supports, the distribution of
     pi over the nondegenerate cloud: max fiber B2, #classes; the fibers
     are the arrangement vertices (multi-root S live there).
  2. heavy-line exhaustion: all lines through pairs of the top-K heaviest
     fibers (the structured enemies), exact mass of each = exact trinomial
     cut; report the global max and compare to 810.
  3. p-independence: repeat at p = 257.
"""
from collections import Counter
from itertools import combinations

import numpy as np
import vanish

S_, R_ = 16, 8
TOPK = 32


def e_vec(vals, p):
    e = [1] + [0] * len(vals)
    for v in vals:
        for i in range(len(vals), 0, -1):
            e[i] = (e[i] + v * e[i - 1]) % p
    return e


def build(p):
    dom = list(vanish.subgroup(p, S_))
    subsets = list(combinations(range(S_), R_))  # noqa: F841
    V = vanish.moment_cloud(p, dom, R_).astype(np.int64)
    return dom, V


def census(p):
    dom, V = build(p)
    print(f"=== p = {p} ===")
    results = {}
    glob = (0, None, None)
    B2max = (0, None)
    for tri in combinations(range(1, 9), 3):
        i, j, l = tri
        ei, ej, el = V[:, i], V[:, j], V[:, l]
        nd = (ei != 0) & (ej != 0) & (el != 0)
        inv = np.zeros(len(V), dtype=np.int64)
        idx = np.where(nd)[0]
        inv[idx] = np.array([int(x) for x in vanish.inv_mod([int(x) for x in ei[idx]], p)])
        u = (ej * inv) % p
        v = (el * inv) % p
        fibers = Counter(zip(u[idx].tolist(), v[idx].tolist()))
        mx = fibers.most_common(1)[0]
        if mx[1] > B2max[0]:
            B2max = (mx[1], tri)
        # heavy-line exhaustion
        tops = fibers.most_common(TOPK)
        best = (0, None)
        seen = set()
        for a_ in range(len(tops)):
            (u1, v1), m1 = tops[a_]
            for b_ in range(a_ + 1, len(tops)):
                (u2, v2), m2 = tops[b_]
                # line through the two points: alpha*u + beta*v + gamma = 0
                alpha = (v1 - v2) % p
                beta = (u2 - u1) % p
                gamma = (u1 * v2 - u2 * v1) % p
                key = None
                # normalize
                for c in (alpha, beta, gamma):
                    if c % p:
                        cinv = pow(int(c), p - 2, p)
                        key = (alpha * cinv % p, beta * cinv % p,
                               gamma * cinv % p)
                        break
                if key in seen:
                    continue
                seen.add(key)
                mass = int((((alpha * u + beta * v + gamma) % p == 0) & nd).sum())
                if mass > best[0]:
                    best = (mass, (int(alpha), int(beta), int(gamma)))
        results[tri] = (mx[1], len(fibers), best[0])
        if best[0] > glob[0]:
            glob = (best[0], tri, best[1])
    top_line = sorted(results.items(), key=lambda kv: -kv[1][2])[:6]
    top_fib = sorted(results.items(), key=lambda kv: -kv[1][0])[:4]
    print(f"  max bi-ratio fiber B2 = {B2max[0]} at supp {B2max[1]}")
    print("  heaviest fibers per support (top 4):")
    for tri, (b2, ncl, lm) in top_fib:
        print(f"    supp {tri}: B2={b2}, #classes={ncl}")
    print("  heaviest LINES (nondeg trinomial mass, top 6):")
    for tri, (b2, ncl, lm) in top_line:
        print(f"    supp {tri}: max line mass = {lm}")
    print(f"  GLOBAL max nondegenerate line mass = {glob[0]} at supp {glob[1]}"
          f"  (target: <= ~810 minus degenerate terms)")
    return glob, B2max


if __name__ == "__main__":
    census(65537)
    census(257)
