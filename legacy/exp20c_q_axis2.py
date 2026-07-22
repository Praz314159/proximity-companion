"""
Experiment 20c (lean): the q-axis at s = 32 via exact single-bucket MitM.
Buckets queried per (p, q): rung lambda, zero, 80 subset-derived lambda,
80 random lambda. Reference: M_struct(32,16,q) + C(32,16)/p^q.
Cross-check: q=1 max from DP must be <= max bucket found at its argmax lambda
(we query the DP argmax lambda explicitly as well).
"""
import numpy as np
from math import comb
from itertools import combinations
import random
import sys

sys.path.insert(0, "/Users/prashanth/Desktop/Research/cryptography/proximity_explorations/useful_families")
from useful_families import subgroup, is_prime

s, r = 32, 16
random.seed(11)


def mstruct(q):
    t = 0
    while 2 ** t - 1 < q:
        t += 1
    b, r0 = divmod(r, 2 ** t)
    return comb(s // 2 ** t - (1 if r0 else 0), b)


def top_coeffs(els, q, p):
    e = [1] + [0] * q
    c = 0
    for a in els:
        c += 1
        for i in range(min(c, q), 0, -1):
            e[i] = (e[i] + a * e[i - 1]) % p
    return tuple(e[1:])


def signed(t, p):
    # coefficient of Y^{r-i} in prod (Y - a) is c_i = (-1)^i e_i
    return [1] + [(-1) ** i * t[i - 1] % p for i in range(1, len(t) + 1)]


def make_tables(G, q, p):
    tabs = []
    for H in (G[:16], G[16:]):
        tab = {}
        for j in range(0, 17):
            for A in combinations(H, j):
                key = (j, top_coeffs(A, q, p))
                tab[key] = tab.get(key, 0) + 1
        tabs.append(tab)
    # B-side as list of (size, signed-coeff list, count) for fast iteration
    blist = [(j, signed(b, p), c) for (j, b), c in tabs[1].items()]
    return tabs[0], blist


def bucket(lam, tA, blist, q, p):
    cl = signed(lam, p)
    tot = 0
    for j, cb, cnt in blist:
        ca = [1] + [0] * q
        for i in range(1, q + 1):
            acc = 0
            for u in range(0, i):
                acc += ca[u] * cb[i - u]
            ca[i] = (cl[i] - acc) % p
        a = tuple((-1) ** i * ca[i] % p for i in range(1, q + 1))
        v = tA.get((r - j, a))
        if v:
            tot += v * cnt
    return tot


def rung_lambda(G, q, p):
    t = 0
    while 2 ** t - 1 < q:
        t += 1
    b, r0 = divmod(r, 2 ** t)
    ncos = s // 2 ** t
    cosets = [[G[(i + j * ncos) % s] for j in range(2 ** t)] for i in range(ncos)]
    S = cosets[0][:r0]
    for cset in cosets[1:1 + b]:
        S += cset
    return top_coeffs(S, q, p)


def dp_q1(p):
    G = subgroup(p, s)
    T = np.zeros((r + 1, p), dtype=np.int64)
    T[0, 0] = 1
    c = 0
    for g in G:
        c += 1
        for j in range(min(c, r), 0, -1):
            T[j] += np.roll(T[j - 1], g)
    return int(T[r].max()), int(T[r].argmax())


print(f"{'p':>7} {'q':>2} {'Mstr':>5} {'pigeon':>11} {'rung':>7} {'zero':>7} "
      f"{'best':>8} {'ref':>11} {'ratio':>6} src")
for p in (97, 3457, 47041, 89633):
    if not is_prime(p) or (p - 1) % s:
        continue
    G = subgroup(p, s)
    dpmax, dparg = dp_q1(p)
    for q in range(1, 9):
        tA, blist = make_tables(G, q, p)
        cands = [("rung", rung_lambda(G, q, p)), ("zero", (0,) * q)]
        if q == 1:
            cands.append(("dparg", (dparg,)))
        if q == 2 and p == 97:
            # full q=2 cross-check against joint DP (exp18-style)
            T2 = [np.zeros((p, p), dtype=np.int64) for _ in range(r + 1)]
            T2[0][0, 0] = 1
            idx = np.arange(p)
            cc = 0
            for g in G:
                cc += 1
                for j in range(min(cc, r), 0, -1):
                    src = T2[j - 1]
                    dest = np.zeros_like(src)
                    rows = (idx + g) % p
                    for e1 in range(p):
                        dest[rows[e1]] += np.roll(src[e1], (g * e1) % p)
                    T2[j] += dest
            N2 = T2[r]
            dp2max = int(N2.max())
            a1, a2 = np.unravel_index(int(N2.argmax()), N2.shape)
            cands.append(("dp2arg", (int(a1), int(a2))))
        for _ in range(80):
            S = random.sample(G, r)
            cands.append(("subset", top_coeffs(S, q, p)))
        for _ in range(80):
            cands.append(("rand", tuple(random.randrange(p) for _ in range(q))))
        vals = {}
        best, argsrc = -1, ""
        for src, lam in cands:
            v = bucket(lam, tA, blist, q, p)
            vals[src] = max(vals.get(src, 0), v)
            if v > best:
                best, argsrc = v, src
        ref = mstruct(q) + comb(s, r) / p ** q
        note = ""
        if q == 1:
            assert vals["dparg"] == dpmax, "MitM disagrees with DP!"
            note = " [DP xcheck OK]"
        if q == 2 and p == 97:
            assert vals["dp2arg"] == dp2max and best <= dp2max, \
                f"q=2 MitM disagrees with joint DP: {vals['dp2arg']} vs {dp2max}"
            note = f" [q2 DP xcheck OK, max={dp2max}]"
        print(f"{p:>7} {q:>2} {mstruct(q):>5} {comb(s, r) / p**q:>11.4g} "
              f"{vals['rung']:>7} {vals['zero']:>7} {best:>8} {ref:>11.4g} "
              f"{best / ref:>6.3f} {argsrc}{note}", flush=True)
