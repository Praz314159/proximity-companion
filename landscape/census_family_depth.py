"""Depth census of the zoo families at (s, k) = (16, 7).

For each family word, decode at agreement t = 8..12 and report L_t with
agreement profiles — i.e., count the t-cliques of each family's cut, by the
verified identity. Reference rows: the dedicated depth-2 constructions
(additive C.5 rung word; multiplicative fold-ladder word on mu_8 composed
with x^2, predicted class C(8,5)/8 = 7 at agreement 10).

Words (p = 65537 unless noted; also run 257 and 97):
  top:      x^7 - gamma x^15   (best gamma)
  additive: x^8                (e_1 bucket, sigma = 0)
  e4 NEW:   x^11
  ratio NEW:x^13 - rho x^9     (best rho from zoo2)
  add-q2:   C.5 word, r=9, q=2 (rung_lambda_e)
  mult-q2:  x^8 - gamma x^14   (fold + top-freeze; best gamma in mu_8-image)
"""
from collections import Counter

import numpy as np
import vanish

S_, K_ = 16, 7
TS = [8, 9, 10, 11, 12]


def decode_profile(p, dom, w, t):
    members = vanish.list_decode(p, dom, K_, w, t)
    if not members:
        return 0, {}
    P = np.array(members, dtype=np.int64)
    agree = (P == np.array(w, dtype=np.int64)[None, :]).sum(axis=1)
    return len(members), dict(sorted(Counter(agree.tolist()).items()))


def mono(dom, p, pairs):
    return [sum(c * pow(x, d, p) for d, c in pairs) % p for x in dom]


def census(p):
    dom = list(vanish.subgroup(p, S_))
    zeta = dom[1]
    words = {}
    # top: gamma = (-1)^{r+1} zeta^c, r=8 -> gamma = -zeta^c; take best c by L_8
    best = (0, None)
    for c in range(S_):
        w = mono(dom, p, [(7, 1), (15, -pow(zeta, c, p) * (-1) % p * -1 % p)])
        # r=8: gamma=(-1)^{r+1} lam = -lam; word = x^7 - gamma x^15 = x^7 + lam x^15
        w = mono(dom, p, [(7, 1), (15, pow(zeta, c, p))])
        L, _ = decode_profile(p, dom, w, 8)
        if L > best[0]:
            best = (L, w)
    words['top  x^7+lam x^15'] = best[1]
    words['add  x^8'] = mono(dom, p, [(8, 1)])
    words['e4   x^11'] = mono(dom, p, [(11, 1)])
    # ratio: recompute best rho at this prime (freeze e6 = rho e2 -> word
    # x^13 - rho x^9 up to sign conventions; scan rho over observed ratios)
    from itertools import combinations
    from census_cut_families import e_vec
    subsets = list(combinations(range(S_), 8))
    V = np.zeros((len(subsets), 9), dtype=np.int64)
    for i, S in enumerate(subsets):
        V[i] = e_vec([dom[j] for j in range(S_) if j not in S], p)
    e2, e6 = V[:, 2], V[:, 6]
    nz = e2 != 0
    inv = np.array([pow(int(x), p - 2, p) for x in e2[nz]])
    rc = Counter(((e6[nz] * inv) % p).tolist())
    rho = rc.most_common(1)[0][0]
    words[f'ratio x^13-{rho}x^9'] = mono(dom, p, [(13, 1), (9, -rho % p)])
    # additive depth-2 rung word (r=9, q=2, k=7)
    lam = vanish.rung_lambda_e(p, S_, 9, 2)
    words['addq2 C.5(r9,q2)'] = mono(
        dom, p, [(9, 1)] + [((9 - 1 - i), ((-1) ** (i + 1)) * (v % p) % p)
                            for i, v in enumerate(lam)])
    # multiplicative fold-ladder word: x^8 - gamma x^14, gamma in squares
    bestm = (0, None, None)
    for c in range(8):
        g = pow(zeta, 2 * c, p)
        w = mono(dom, p, [(8, 1), (14, -g % p)])
        L, _ = decode_profile(p, dom, w, 9)
        if L > bestm[0]:
            bestm = (L, w, c)
    words['multq2 x^8-g x^14'] = bestm[1]

    print(f"=== p = {p} ===")
    print(f"{'word':24s}" + "".join(f"  t={t}" for t in TS))
    rows = {}
    for name, w in words.items():
        Ls = []
        profs = []
        for t in TS:
            L, prof = decode_profile(p, dom, w, t)
            Ls.append(L)
            profs.append(prof)
        rows[name] = (Ls, profs)
        print(f"{name:24s}" + "".join(f"  {L:4d}" for L in Ls)
              + f"   profile@9: {profs[1]}")
    return rows


if __name__ == "__main__":
    for p in (65537, 257, 97):
        census(p)
