"""Stage 36 — the p = 17 tier-accident identity card.

Dissects the first known tier accident (thm:signflip-complete /
notes sec:fold-recursion): at p = 17 the sign-flip word at (16,7,9)
has L = 24, six members beyond the 18 global ones. Checks:

  1. L = 24 at p = 17; exactly 6 extra members beyond the 18 global
     agreement-set patterns (interval orbit + four quadratic pairs
     + pure-odd pair).
  2. Anatomy: every extra has fiber profile (2,5) — a profile absent
     from the global list.
  3. Local-not-global: the extra family is closed under negation
     (A -> -A) and shift-8 (A -> A+8), but NOT under the Galois
     maps A -> 3A, A -> 9A.
  4. The coincidence: 4^2 = -1 mod 17 (17 = 4^2 + 1 = N(4+i)) —
     the spike weight collides with the conductor-4 point.
  5. Residue law: for each accident subset, both obstruction norms
     N(det1), N(det2) are supported at exactly {2, 17}, with
     v_17 >= 2 on each (the conjugate-pair structure).
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), ".."))
import vanish  # noqa: E402

P1, P2 = 2130706433, 2281701377
UNITS = [1, 3, 5, 7, 9, 11, 13, 15]
GLOBAL_REPS = ([0, 1, 3, 4, 9, 10, 11, 12, 14],
               [0, 1, 4, 6, 7, 9, 10, 12, 15],
               [1, 2, 3, 4, 6, 8, 9, 11, 12],
               [1, 2, 4, 7, 8, 9, 12, 14, 15],
               [0, 1, 4, 5, 6, 8, 9, 12, 13, 14])


def decode_sets(P):
    vs = vanish.VsSpace(P, 16, 7)
    D = vs.domain()
    tv = [(pow(x, 7, P) + pow(x, 15, P)) % P for x in D]
    w = tv[:]
    w[0] = (w[0] - 4) % P
    w[8] = (w[8] + 4) % P
    members = {}
    for sub in itertools.combinations(range(16), 9):
        xs = [D[j] for j in sub]
        dinvs = []
        for j in range(9):
            d = 1
            for j2 in range(9):
                if j2 != j:
                    d = d * ((xs[j] - xs[j2]) % P) % P
            dinvs.append(pow(d, P - 2, P))
        sig1 = sum(xs) % P
        c8 = sum(w[i] * dinvs[j] for j, i in enumerate(sub)) % P
        if c8:
            continue
        c7 = (-sum(w[i] * (sig1 - xs[j]) % P * dinvs[j]
                   for j, i in enumerate(sub))) % P
        if c7:
            continue
        vals = []
        for m in range(16):
            x = D[m]
            acc = 0
            for j, i in enumerate(sub):
                num, den = 1, 1
                for j2 in range(9):
                    if j2 != j:
                        num = num * ((x - xs[j2]) % P) % P
                        den = den * ((xs[j] - xs[j2]) % P) % P
                acc = (acc + w[i] * num % P * pow(den, P - 2, P)) % P
            vals.append(acc)
        key = tuple(vals)
        if key not in members:
            members[key] = frozenset(j for j in range(16)
                                     if vals[j] == w[j])
    return members


def factor_small(n):
    fs = {}
    d = 2
    while d * d <= n and d < 10 ** 7:
        while n % d == 0:
            fs[d] = fs.get(d, 0) + 1
            n //= d
        d += 1
    if n > 1:
        fs[n] = fs.get(n, 0) + 1
    return fs


def embeddings(p):
    for g in range(3, 100):
        if all(pow(g, (p - 1) // q, p) != 1
               for q in factor_small(p - 1)):
            r = pow(g, (p - 1) // 16, p)
            return [pow(r, k, p) for k in range(1, 16, 2)]
    raise RuntimeError


def modpow_arr(b, e, p):
    r = np.ones_like(b)
    b = b % p
    while e:
        if e & 1:
            r = r * b % p
        b = b * b % p
        e >>= 1
    return r


def dets_for(p, SUBS):
    ns = len(SUBS)
    out1 = np.zeros((8, ns), dtype=np.int64)
    out2 = np.zeros((8, ns), dtype=np.int64)
    for e, om in enumerate(embeddings(p)):
        x = np.array([pow(om, j, p) for j in range(16)],
                     dtype=np.int64)
        w2 = np.array([(2 * pow(int(xx), 7, p)
                        + 2 * pow(int(xx), 15, p)) % p for xx in x],
                      dtype=np.int64)
        w2[0] = (w2[0] - 8) % p
        w2[8] = (w2[8] + 8) % p
        X = x[SUBS]
        W = w2[SUBS]
        diffs = (X[:, :, None] - X[:, None, :]) % p
        Dm = np.ones((ns, 9), dtype=np.int64)
        V = np.ones(ns, dtype=np.int64)
        for a in range(9):
            for b in range(9):
                if a != b:
                    Dm[:, a] = Dm[:, a] * diffs[:, a, b] % p
                if a < b:
                    V = V * diffs[:, b, a] % p
        Dinv = modpow_arr(Dm, p - 2, p)
        sig1 = X.sum(axis=1) % p
        c8 = (W * Dinv % p).sum(axis=1) % p
        c7 = (p - (W * ((sig1[:, None] - X) % p) % p * Dinv
                   % p).sum(axis=1) % p) % p
        out1[e] = c8 * V % p
        out2[e] = c7 * V % p
    return out1, out2


def coeffs_mod(vals, p):
    om = embeddings(p)
    n = 8
    ns = vals.shape[1]
    M = [[pow(o, k, p) for k in range(n)]
         + [1 if i == j else 0 for j in range(n)]
         for i, o in enumerate(om)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] % p)
        M[col], M[piv] = M[piv], M[col]
        inv = pow(M[col][col], p - 2, p)
        M[col] = [v * inv % p for v in M[col]]
        for r in range(n):
            if r != col and M[r][col]:
                f = M[r][col]
                M[r] = [(a - f * b) % p
                        for a, b in zip(M[r], M[col])]
    Einv = np.array([row[n:] for row in M], dtype=np.int64)
    out = np.zeros((ns, 8), dtype=np.int64)
    for k in range(n):
        acc = np.zeros(ns, dtype=np.int64)
        for e in range(n):
            acc = (acc + Einv[k][e] * vals[e]) % p
        out[:, k] = acc
    return out


def norm8(coef):
    n = 8
    M = [[0] * n for _ in range(n)]
    for k, c in enumerate(coef):
        c = int(c)
        if c:
            for i in range(n):
                e = k + i
                if e < 8:
                    M[e][i] += c
                else:
                    M[e - 8][i] -= c
    prev = 1
    for col in range(n - 1):
        if M[col][col] == 0:
            piv = next((r for r in range(col + 1, n) if M[r][col]),
                       None)
            if piv is None:
                continue
            M[col], M[piv] = M[piv], M[col]
            M[col] = [-v for v in M[col]]
        for r in range(col + 1, n):
            for c2 in range(col + 1, n):
                M[r][c2] = (M[r][c2] * M[col][col]
                            - M[r][col] * M[col][c2]) // prev
        prev = M[col][col] if M[col][col] else prev
    return abs(M[n - 1][n - 1])


def main():
    known = set()
    for m in UNITS:
        known.add(frozenset((m * j) % 16 for j in range(9)))
    for rep in GLOBAL_REPS:
        for m in UNITS:
            known.add(frozenset((m * j) % 16 for j in rep))

    members = decode_sets(17)
    sets17 = set(members.values())
    extras = sorted((s for s in sets17 if s not in known),
                    key=sorted)
    ok1 = len(members) == 24 and len(extras) == 6

    ok2 = all(
        (sum(1 for j in range(8) if j in A and j + 8 in A),
         sum(1 for j in range(8) if (j in A) != (j + 8 in A)))
        == (2, 5) for A in extras)

    ex = set(extras)
    ok3 = (all(frozenset((j + 8) % 16 for j in A) in ex
               for A in extras)
           and all(frozenset((-j) % 16 for j in A) in ex
                   for A in extras)
           and not all(frozenset((3 * j) % 16 for j in A) in ex
                       for A in extras)
           and not all(frozenset((9 * j) % 16 for j in A) in ex
                       for A in extras))

    ok4 = pow(4, 2, 17) == 16

    SUBS = np.array([sorted(A) for A in extras], dtype=np.int64)
    d1p1, d2p1 = dets_for(P1, SUBS)
    d1p2, d2p2 = dets_for(P2, SUBS)
    c1p1 = coeffs_mod(d1p1, P1)
    c2p1 = coeffs_mod(d2p1, P1)
    c1p2 = coeffs_mod(d1p2, P2)
    c2p2 = coeffs_mod(d2p2, P2)
    M12 = P1 * P2
    inv1 = pow(P1, P2 - 2, P2)

    def crt(a1, a2):
        t = (int(a2) - int(a1)) % P2 * inv1 % P2
        v = (int(a1) + P1 * t) % M12
        return v - M12 if v > M12 // 2 else v

    ok5 = True
    for s in range(len(SUBS)):
        for cp, cq in ((c1p1, c1p2), (c2p1, c2p2)):
            coef = [crt(cp[s, k], cq[s, k]) for k in range(8)]
            fs = factor_small(norm8(coef))
            if set(fs) != {2, 17} or fs.get(17, 0) < 2:
                ok5 = False

    checks = [("L = 24 at p=17 with exactly 6 extras", ok1),
              ("all extras have profile (2,5)", ok2),
              ("extras: neg/shift-8 closed, Galois-broken", ok3),
              ("the coincidence 4^2 = -1 mod 17", ok4),
              ("residue law: N(det) = 2^a * 17^(>=2) exactly", ok5)]
    fails = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        fails += 0 if ok else 1
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
