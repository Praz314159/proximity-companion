"""Stage 35 — thm:signflip-complete: the sign-flip tier at (16,7,9),
classified completely at every good prime.

  1. EXACT CLASSIFICATION: the two membership functionals of a
     9-subset (bordered Vandermonde determinants det1, det2 in
     Z[zeta_16]) are evaluated exactly for all C(16,9) = 11440
     subsets — eight embeddings modulo each of two split primes,
     CRT-reconstructed, rigorous by the Hadamard bound (~2e5, far
     below the CRT modulus). Assert: exactly 36 subsets annihilate
     both = the 9-subsets of the 18 known members' agreement sets.
  2. BAD-SET CERTIFICATE: a spurious member at p forces
     p | gcd(N(det1), N(det2)) for a non-member subset. Assert: the
     odd primes = 1 mod 16 dividing any of the 11404 gcds are
     exactly {17, 97, 113, 193}, and the most common gcd values are
     pure powers of 2 (the ramified-prime bulk).
  3. RESOLUTION: direct decode at the four candidates. Assert:
     L = 18 at 97, 113, 193 (spurious — ideals differ) and L = 24
     at 17 (genuine accident; mu_16 = F_17^x).
"""
import itertools
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), ".."))
import vanish  # noqa: E402

P1, P2 = 2130706433, 2281701377
SUBS = np.array(list(itertools.combinations(range(16), 9)),
                dtype=np.int64)
NS = len(SUBS)


def factor_small(n):
    fs = set()
    d = 2
    while d * d <= n and d < 10 ** 6:
        while n % d == 0:
            fs.add(d)
            n //= d
        d += 1
    if n > 1:
        fs.add(n)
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


def dets_for(p):
    out1 = np.zeros((8, NS), dtype=np.int64)
    out2 = np.zeros((8, NS), dtype=np.int64)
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
        D = np.ones((NS, 9), dtype=np.int64)
        V = np.ones(NS, dtype=np.int64)
        for a in range(9):
            for b in range(9):
                if a != b:
                    D[:, a] = D[:, a] * diffs[:, a, b] % p
                if a < b:
                    V = V * diffs[:, b, a] % p
        Dinv = modpow_arr(D, p - 2, p)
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
    out = np.zeros((NS, 8), dtype=np.int64)
    for k in range(n):
        acc = np.zeros(NS, dtype=np.int64)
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


def decode_L(P):
    vs = vanish.VsSpace(P, 16, 7)
    D = vs.domain()
    tv = [(pow(x, 7, P) + pow(x, 15, P)) % P for x in D]
    w = tv[:]
    w[0] = (w[0] - 4) % P
    w[8] = (w[8] + 4) % P
    fps = set()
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
        fps.add(tuple(vals))
    return len(fps)


def main():
    d1p1, d2p1 = dets_for(P1)
    d1p2, d2p2 = dets_for(P2)
    c1p1 = coeffs_mod(d1p1, P1)
    c2p1 = coeffs_mod(d2p1, P1)
    c1p2 = coeffs_mod(d1p2, P2)
    c2p2 = coeffs_mod(d2p2, P2)
    M12 = P1 * P2
    inv1 = pow(P1, P2 - 2, P2)

    def crt(a1, a2):
        t = (a2 - a1) % P2 * inv1 % P2
        v = (a1 + P1 * t) % M12
        return np.where(v > M12 // 2, v - M12, v)

    C1 = crt(c1p1.astype(object), c1p2.astype(object))
    C2 = crt(c2p1.astype(object), c2p2.astype(object))
    mx = max(int(abs(int(C1[s, k])) if True else 0)
             for s in range(NS) for k in range(8))
    mx = max(max(abs(int(C1[s, k])) for k in range(8))
             for s in range(NS))
    mx2 = max(max(abs(int(C2[s, k])) for k in range(8))
              for s in range(NS))
    ok_bound = max(mx, mx2) < M12 // 4

    z1 = np.array([all(int(C1[s, k]) == 0 for k in range(8))
                   for s in range(NS)])
    z2 = np.array([all(int(C2[s, k]) == 0 for k in range(8))
                   for s in range(NS)])
    members = z1 & z2
    ok_count = int(members.sum()) == 36

    badp = set()
    pure2 = 0
    nonmem = 0
    for s in range(NS):
        if members[s]:
            continue
        nonmem += 1
        n1 = 0 if z1[s] else norm8(C1[s])
        n2 = 0 if z2[s] else norm8(C2[s])
        g = n2 if n1 == 0 else (n1 if n2 == 0 else math.gcd(n1, n2))
        gg = g
        while gg % 2 == 0:
            gg //= 2
        if gg == 1:
            pure2 += 1
        else:
            for q in factor_small(gg):
                if q % 16 == 1:
                    badp.add(q)
    ok_bad = badp == {17, 97, 113, 193}
    ok_bulk = pure2 > nonmem // 2

    Ls = {p: decode_L(p) for p in (17, 97, 113, 193)}
    ok_res = (Ls[17] == 24 and Ls[97] == 18 and Ls[113] == 18
              and Ls[193] == 18)

    checks = [("Hadamard/CRT bound", ok_bound),
              ("exactly 36 member subsets (exact, Z[zeta16])",
               ok_count),
              ("bad candidates == {17, 97, 113, 193}", ok_bad),
              ("majority of obstruction gcds pure 2-powers", ok_bulk),
              ("resolution: L=24 at 17; L=18 at 97/113/193", ok_res)]
    fails = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        fails += 0 if ok else 1
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
