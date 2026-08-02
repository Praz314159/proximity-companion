"""Stage 40 — the full-spectrum assembly of the gamma = 1 cell at
(16,7,9) (notes sec:even-channel, the assembly theorem).

Builds every branch of the spectrum in closed form — the four
anchored strata (the balanced-ladder square linear systems of stages
37-39) and the 189 type-B root sets with their lambda-lines and
member fingerprints — and asserts:

  1. The spectrum formula
         L(lambda) = | anchored(lambda)  UNION
                       {type-B members with a line through lambda} |
     (set union: a root set satisfying BOTH its line conditions is a
     both-spike member that the anchored strata also capture —
     counting it twice was the assembly's one subtlety).
  2. Sign-flip reassembly: 8 anchored (the interval orbit) + 10
     type-B = 18; and the DERIVED global maximum over all special
     points is 18, attained at the sign-flip: the cell's top tier is
     a derived quantity.
  3. Sampled lambdas across every category (top tiers, anchored
     points, pure lines, crossings, a generic point with L = 0, and
     the two former double-count mismatch points) satisfy
     predicted == exhaustively decoded.
"""
import itertools
import os
import sys
from collections import defaultdict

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
    NONREAL = [D16[j] for j in range(16) if j not in (0, 8)]

    def inv(a):
        return pow(a, P - 2, P)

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

    anchored = defaultdict(set)

    def emit(la, lb, qE, qO, want_d):
        qv = tuple((qE[D16[2 * j % 16]]
                    + D16[j] * qO[D16[2 * j % 16]]) % P
                   for j in range(16))
        w = w0[:]
        w[0] = (w[0] + la) % P
        w[8] = (w[8] + lb) % P
        agr = [j for j in range(16) if qv[j] == w[j]]
        d = sum(1 for j in range(8)
                if j in agr and (j + 8) in agr)
        u = sum(1 for j in range(8)
                if (j in agr) != ((j + 8) in agr))
        if (d == want_d and 2 * d + u >= 9
                and 0 in agr and 8 in agr):
            anchored[(la, lb)].add(qv)

    # d=3 (corrected: parameterized by the 3 shared zeros;
    # the 4th root rho = gamma/(y1 y2 y3) is DETERMINED and may land
    # at 1 (diagonal members) or coincide with a shared zero)
    for sh in itertools.combinations(D8[1:], 3):
        y1, y2, y3 = sh
        rho = inv(y1 * y2 % P * y3 % P)
        roots = [y1, y2, y3, rho]
        e1 = sum(roots) % P
        e2 = sum(roots[i] * roots[j] for i in range(4)
                 for j in range(i + 1, 4)) % P
        e3 = sum(roots[i] * roots[j] % P * roots[k]
                 for i in range(4) for j in range(i + 1, 4)
                 for k in range(j + 1, 4)) % P
        qO = {y: (e1 * y % P * y + (P - e2) * y + e3) % P
              for y in D8}
        phi1 = 1
        for r in roots:
            phi1 = phi1 * ((1 - r) % P) % P
        nuO = (P - phi1) % P
        used = {1, y1, y2, y3, rho}
        for ystar in D8:
            if ystar in used:
                continue
            den = 1
            for yi in sh:
                den = den * ((ystar - yi) % P) % P
            Ost = (T8[ystar] - qO[ystar]) % P
            for xstar in SQRT[ystar]:
                c = xstar * Ost % P * inv(den) % P
                qE = {y: c * ((y - y1) % P) % P
                      * ((y - y2) % P) % P * ((y - y3) % P) % P
                      for y in D8}
                emit((qE[1] + nuO) % P, (qE[1] - nuO) % P,
                     qE, qO, 4)

    # d=2
    for pair in itertools.combinations(D8[1:], 2):
        y1, y2 = pair
        delta = inv(y1 * y2 % P)
        Wff = [y for y in D8 if y != 1 and y not in pair]
        for H in itertools.combinations(Wff, 3):
            for xs in itertools.product(*[SQRT[w] for w in H]):
                sol = solveN(
                    [[1, w, x] for w, x in zip(H, xs)],
                    [x * ((w * w + delta) % P) % P * inv(w) % P
                     for w, x in zip(H, xs)])
                if sol is None:
                    continue
                c0, c1, beta = sol
                Q = {y: (y * y - beta * y + delta) % P
                     for y in D8}
                qE = {y: (c0 + c1 * y) % P * ((y - y1) % P) % P
                      * ((y - y2) % P) % P for y in D8}
                qO = {y: (T8[y] - ((y - y1) % P)
                          * ((y - y2) % P) % P * Q[y] % P
                          * inv(y) % P) % P for y in D8}
                phi1 = (((1 - y1) % P) * ((1 - y2) % P) % P
                        * Q[1] % P)
                nuO = (P - phi1) % P
                emit((qE[1] + nuO) % P, (qE[1] - nuO) % P,
                     qE, qO, 3)

    # d=1
    for y1 in D8[1:]:
        c3 = (P - inv(y1)) % P
        Wff = [y for y in D8 if y != 1 and y != y1]
        for H in itertools.combinations(Wff, 5):
            for xs in itertools.product(*[SQRT[w] for w in H]):
                rows = [[1, w, w * w % P, (P - x * w % P) % P,
                         (P - x) % P] for w, x in zip(H, xs)]
                rhs = [x * ((pow(w, 3, P) + c3) % P) % P
                       * inv(w) % P for w, x in zip(H, xs)]
                sol = solveN(rows, rhs)
                if sol is None:
                    continue
                a0, a1, a2, ca, cb = sol
                Cub = {y: (pow(y, 3, P) + ca * y % P * y
                           + cb * y + c3) % P for y in D8}
                qE = {y: (a0 + a1 * y + a2 * y % P * y) % P
                      * ((y - y1) % P) % P for y in D8}
                qO = {y: (T8[y] - ((y - y1) % P) * Cub[y] % P
                          * inv(y) % P) % P for y in D8}
                nuO = (P - ((1 - y1) % P) * Cub[1] % P) % P
                emit((qE[1] + nuO) % P, (qE[1] - nuO) % P,
                     qE, qO, 2)

    # d=0
    Wf = D8[1:]
    for xs in itertools.product(*[SQRT[w] for w in Wf]):
        rows = []
        rhs = []
        for w, x in zip(Wf, xs):
            rows.append([1, w, w * w % P, pow(w, 3, P),
                         x, x * w % P, x * w % P * w % P])
            rhs.append(x * ((pow(w, 4, P) + 1) % P) % P
                       * inv(w) % P)
        sol = solveN(rows, rhs)
        if sol is None:
            continue
        e0, e1, e2, e3, c0, c1, c2 = sol
        qE = {y: (e0 + e1 * y + e2 * y % P * y
                  + e3 * pow(y, 3, P)) % P for y in D8}
        qO = {y: (c0 + c1 * y + c2 * y % P * y) % P for y in D8}
        nuO = (P - (2 - qO[1]) % P) % P
        emit((qE[1] + nuO) % P, (qE[1] - nuO) % P, qE, qO, 1)

    # type-B census with fingerprints
    tb = []
    for R in itertools.combinations(NONREAL, 8):
        pr = 1
        for r in R:
            pr = pr * r % P
        if pr != 1:
            continue
        p1 = 1
        pm1 = 1
        for r in R:
            p1 = p1 * ((1 - r) % P) % P
            pm1 = pm1 * ((P - 1 - r) % P) % P
        A = (P - p1) % P
        B = pm1
        qv = []
        for j in range(16):
            x = D16[j]
            phi = 1
            for r in R:
                phi = phi * ((x - r) % P) % P
            tval = (pow(x, 7, P) + pow(x, 15, P)) % P
            qv.append((tval - phi * inv(x)) % P)
        tb.append((A, B, tuple(qv)))
    ok_tb = len(tb) == 189

    def predicted(la, lb):
        mem = set(anchored.get((la, lb), set()))
        for A, B, qv in tb:
            if A == la or B == lb:
                mem.add(qv)
        return len(mem)

    def decode_L(la, lb):
        w = w0[:]
        w[0] = (w[0] + la) % P
        w[8] = (w[8] + lb) % P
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
            c8 = sum(w[i] * dinvs[j]
                     for j, i in enumerate(sub)) % P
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
        return len(fps)

    sfl = ((P - 4) % P, 4)
    ok_sf = (len(anchored.get(sfl, set())) == 8
             and predicted(*sfl) == 18)

    best = [(predicted(*lam), lam) for lam in anchored]
    Avs = {A for A, B, q in tb}
    Bvs = {B for A, B, q in tb}
    for A in Avs:
        for B in Bvs:
            v = predicted(A, B)
            if v >= 11:
                best.append((v, (A, B)))
    best = sorted(set(best), reverse=True)
    ok_max = best[0] == (18, sfl)

    samples = [sfl, (4, (P - 4) % P),
               (1722748283, 1673456530), (1575228012, 105896349),
               (456894907, 1420686474), (309729628, 407958154),
               (424242, 313131)]
    samples += [lam for v, lam in best[1:4]]
    ok_samp = True
    for lam in dict.fromkeys(samples):
        if predicted(*lam) != decode_L(*lam):
            ok_samp = False

    checks = [("189 type-B root sets", ok_tb),
              ("sign-flip: 8 anchored + type-B union = 18", ok_sf),
              ("derived global max = 18 at the sign-flip", ok_max),
              ("all sampled lambdas: predicted == decoded", ok_samp)]
    fails = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        fails += 0 if ok else 1
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
