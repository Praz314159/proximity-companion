"""Stage 39 — the d=1 anchored stratum (prop:d1-stratum,
notes sec:even-channel).

At (16,7,9), gamma = 1, standard prime: the balanced-ladder square
system at d=1 — shared zero y1; unshared MONIC CUBIC with constant
C(0) = -1/y1 (sign forced by Phi(0) = gamma with an odd number of
prescribed roots — the stratum's one subtlety, caught by the
exhaustive cross-check when first run with +1/y1, which builds
members of the gamma = -1 cell instead) and 2 free coefficients;
q_E = (quadratic)(y - y1) with 3 free; five interference hits give a
5x5 LINEAR system (rows [1, w, w^2, -xw, -x], rhs x(w^3 + C(0))/w).

Asserts:
  1. 1344 configurations, 0 singular, 0 non-codeword (explicit
     codeword check: coefficients 7..15 of the lift vanish).
  2. 768 distinct members: 736 x (2,5) + 32 x (2,6); witness
     multiplicity == C(u,5).
  3. 336 lambda points stacking 276x2 + 52x4 + 8x1.
  4. Heaviest stack fully present in the exhaustive decode.
"""
import itertools
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), ".."))
import vanish  # noqa: E402

P = 2130706433


def main():
    vs = vanish.VsSpace(P, 16, 7)
    D16 = vs.domain()
    D8 = [D16[2 * j] for j in range(8)]
    SQRT = defaultdict(list)
    for j in range(16):
        SQRT[D16[2 * j % 16]].append(D16[j])
    T8 = {y: (pow(y, 3, P) + pow(y, 7, P)) % P for y in D8}
    w0 = [(pow(x, 7, P) + pow(x, 15, P)) % P for x in D16]

    def inv(a):
        return pow(a, P - 2, P)

    def is_codeword(qv):
        for k in range(7, 16):
            acc = 0
            for j in range(16):
                acc = (acc + qv[j]
                       * pow(D16[j], (16 - k) % 16, P)) % P
            if acc % P:
                return False
        return True

    def solveN(rows, rhs):
        n = len(rows)
        M = [r[:] + [v] for r, v in zip(rows, rhs)]
        for col in range(n):
            piv = next((r for r in range(col, n)
                        if M[r][col] % P), None)
            if piv is None:
                return None
            M[col], M[piv] = M[piv], M[col]
            iv = inv(M[col][col])
            M[col] = [v * iv % P for v in M[col]]
            for r in range(n):
                if r != col and M[r][col]:
                    f = M[r][col]
                    M[r] = [(a - f * b) % P
                            for a, b in zip(M[r], M[col])]
        return [M[r][n] for r in range(n)]

    members = {}
    nsing = ncode = 0
    for y1 in D8[1:]:
        c3 = (P - inv(y1)) % P
        Wf = [y for y in D8 if y != 1 and y != y1]
        for H in itertools.combinations(Wf, 5):
            for xs in itertools.product(*[SQRT[w] for w in H]):
                rows = [[1, w, w * w % P, (P - x * w % P) % P,
                         (P - x) % P] for w, x in zip(H, xs)]
                rhs = [x * ((pow(w, 3, P) + c3) % P) % P
                       * inv(w) % P for w, x in zip(H, xs)]
                sol = solveN(rows, rhs)
                if sol is None:
                    nsing += 1
                    continue
                a0, a1, a2, ca, cb = sol
                Cub = {y: (pow(y, 3, P) + ca * y % P * y
                           + cb * y + c3) % P for y in D8}
                qE = {y: (a0 + a1 * y + a2 * y % P * y) % P
                      * ((y - y1) % P) % P for y in D8}
                qO = {y: (T8[y] - ((y - y1) % P) * Cub[y] % P
                          * inv(y) % P) % P for y in D8}
                qv = tuple((qE[D16[2 * j % 16]]
                            + D16[j] * qO[D16[2 * j % 16]]) % P
                           for j in range(16))
                if not is_codeword(qv):
                    ncode += 1
                    continue
                nuE = qE[1]
                nuO = (P - ((1 - y1) % P) * Cub[1] % P) % P
                la = (nuE + nuO) % P
                lb = (nuE - nuO) % P
                w = w0[:]
                w[0] = (w[0] + la) % P
                w[8] = (w[8] + lb) % P
                agr = [j for j in range(16) if qv[j] == w[j]]
                d = sum(1 for j in range(8)
                        if j in agr and (j + 8) in agr)
                u = sum(1 for j in range(8)
                        if (j in agr) != ((j + 8) in agr))
                if (d == 2 and 2 * d + u >= 9
                        and 0 in agr and 8 in agr):
                    members.setdefault((la, lb, qv), []).append(H)
    ok1 = nsing == 0 and ncode == 0

    profs = Counter()
    lam = Counter()
    ok_mult = True
    for (la, lb, qv), wits in members.items():
        w = w0[:]
        w[0] = (w[0] + la) % P
        w[8] = (w[8] + lb) % P
        agr = [j for j in range(16) if qv[j] == w[j]]
        u = sum(1 for j in range(8)
                if (j in agr) != ((j + 8) in agr))
        profs[u] += 1
        lam[(la, lb)] += 1
        if len(wits) != {5: 1, 6: 6}.get(u, -1):
            ok_mult = False
    ok2 = (len(members) == 768 and ok_mult
           and profs == Counter({5: 736, 6: 32}))
    ok3 = (len(lam) == 336 and Counter(lam.values())
           == Counter({2: 276, 4: 52, 1: 8}))

    (la0, lb0), _ = lam.most_common(1)[0]
    w = w0[:]
    w[0] = (w[0] + la0) % P
    w[8] = (w[8] + lb0) % P
    fps = set()
    for sub in itertools.combinations(range(16), 9):
        xs2 = [D16[j] for j in sub]
        dinvs = []
        for j in range(9):
            dd = 1
            for j2 in range(9):
                if j2 != j:
                    dd = dd * ((xs2[j] - xs2[j2]) % P) % P
            dinvs.append(pow(dd, P - 2, P))
        sig1 = sum(xs2) % P
        c8 = sum(w[i] * dinvs[j] for j, i in enumerate(sub)) % P
        if c8:
            continue
        c7 = (-sum(w[i] * (sig1 - xs2[j]) % P * dinvs[j]
                   for j, i in enumerate(sub))) % P
        if c7:
            continue
        vals = []
        for m in range(16):
            x = D16[m]
            acc = 0
            for j, i in enumerate(sub):
                num, dn = 1, 1
                for j3 in range(9):
                    if j3 != j:
                        num = num * ((x - xs2[j3]) % P) % P
                        dn = dn * ((xs2[j] - xs2[j3]) % P) % P
                acc = (acc + w[i] * num % P
                       * pow(dn, P - 2, P)) % P
            vals.append(acc)
        fps.add(tuple(vals))
    pred = {qv for (la, lb, qv) in members if (la, lb) == (la0, lb0)}
    ok4 = pred <= fps

    checks = [("1344 configs, 0 singular, 0 non-codeword", ok1),
              ("768 members = 736x(2,5) + 32x(2,6), mult=C(u,5)",
               ok2),
              ("336 lambda points, 276x2 + 52x4 + 8x1", ok3),
              ("heaviest stack present in exhaustive decode", ok4)]
    fails = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        fails += 0 if ok else 1
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
