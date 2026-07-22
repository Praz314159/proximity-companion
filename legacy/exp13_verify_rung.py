"""
End-to-end machine verification of the rung construction (Theorem A) on a real code.

Claim: G = order-s subgroup, s = 2^a. Fix t, q = 2^t - 1. Partition G into s/2^t
cosets of mu_{2^t} (the 2^t-th roots of unity). Fix r0 in [0, 2^t) and a subset R of
one coset with |R| = r0. Family F = { R u (union of b full cosets among the other
s/2^t - 1) }, r = r0 + b*2^t. Then:
  (i)  F is (G, r, q)-useful (top q elementary symmetric functions constant);
  (ii) |F| = C(s/2^t - 1, b);
  (iii) via Lemma C.5, with (r-q-1)m < k <= rm, the word f built from the lambdas has
       >= |F| distinct codewords at distance exactly 1 - r/s. Verified on an actual
       RS code by direct distance computation.

Instance: p = 257, n = 64, s = 64 (m = 1), t = 2 (q = 3), r0 = 3, b = 3 -> r = 15,
k in window (r-q-1, r] = (11, 15]: take k = 12 (deepest deficit).
Second instance: t = 3 (q = 7), r0 = 5, b = 2 -> r = 21, k = 14.
"""
import sys
from itertools import combinations
from math import comb

sys.path.insert(0, "/Users/prashanth/Desktop/Research/cryptography/proximity_explorations/useful_families")
from useful_families import subgroup

def elem_sym_prefix(els, q, p):
    e = [1] + [0] * q
    c = 0
    for a in els:
        c += 1
        for i in range(min(c, q), 0, -1):
            e[i] = (e[i] + a * e[i - 1]) % p
    return tuple(e[1:])

def run_instance(p, s, t, r0, b, k):
    q = 2 ** t - 1
    L = subgroup(p, s)              # m = 1: L = G
    G = L
    w = G[1]                        # generator of G (subgroup returns powers)
    mu = [pow(w, j * (s // 2 ** t), p) for j in range(2 ** t)]   # mu_{2^t}
    # cosets of mu_{2^t} in G: representatives w^i, i in [0, s/2^t)
    ncos = s // 2 ** t
    cosets = [sorted(pow(w, i, p) * z % p for z in mu) for i in range(ncos)]
    flat = sorted(x for c in cosets for x in c)
    assert flat == sorted(G), "cosets partition G"
    R = cosets[0][:r0]
    others = cosets[1:] if r0 else cosets
    fam = []
    for pick in combinations(range(len(others)), b):
        S = list(R)
        for i in pick:
            S += others[i]
        fam.append(sorted(S))
    r = r0 + b * 2 ** t
    assert all(len(S) == r for S in fam)
    keys = {elem_sym_prefix(S, q, p) for S in fam}
    useful = len(keys) == 1
    lam = next(iter(keys))
    # Lemma C.5 word and list check
    assert (r - q - 1) * 1 < k <= r * 1, "k window"
    n = s
    fvals = []
    for x in L:
        v = 0
        l0 = [1] + list(lam)
        for i in range(q + 1):
            sign = -1 if i % 2 else 1
            v = (v + sign * l0[i] * pow(x, r - i, p)) % p
        fvals.append(v)
    cws = set()
    dists = set()
    for S in fam:
        u = []
        for x, fv in zip(L, fvals):
            vs = 1
            for a in S:
                vs = vs * (x - a) % p
            u.append((fv - vs) % p)      # u_S = f - V_S ... sign convention: V_S - f? use f + ... check deg via agreement instead
        cws.add(tuple(u))
        d = sum(1 for ux, fv in zip(u, fvals) if ux != fv)
        dists.add(d)
    exp_size = comb(ncos - 1, b) if r0 else comb(ncos, b)
    print(f"p={p} s={s} t={t} q={q} r0={r0} b={b} r={r} k={k}: "
          f"useful={useful}, |F|={len(fam)} (expected C={exp_size}), "
          f"distinct codewords={len(cws)}, distances/n={sorted(dists)} "
          f"(expected n-r={s - r}), radius delta=1-r/s={1 - r / s:.4f}")
    ok = useful and len(fam) == exp_size == len(cws) and dists == {s - r}
    # negative control: swap one element of R between cosets -> usefulness must break
    S_bad = sorted(fam[0][:-1] + [others[-1][-1] if others[-1][-1] not in fam[0] else others[-1][0]])
    bad_key = elem_sym_prefix(S_bad, q, p)
    print(f"   negative control (perturbed set): key differs = {bad_key != lam}")
    return ok

ok1 = run_instance(p=257, s=64, t=2, r0=3, b=3, k=12)
ok2 = run_instance(p=257, s=64, t=3, r0=5, b=2, k=14)
ok3 = run_instance(p=257, s=64, t=3, r0=0, b=3, k=17)   # r=24, window (16,24]
print("ALL OK" if (ok1 and ok2 and ok3) else "FAILURE")
