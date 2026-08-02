"""Stage 41 — the mass closure of the gamma = 1 cell
(notes sec:even-channel / sec:counting-outlook).

THE L^2 PAYOFF TEST: the derived spectrum formula must reproduce,
with no free parameters, the tier histogram measured by an
INDEPENDENT instrument (the lambda(S)-vote kernel + exhaustive
decode; dataset resonance-spectrum-sweep/s16_analog.json, cell 0).

  1. Regenerate the 3432 both-spike vote subsets and their 2x2
     solves: exactly 933 distinct candidate lambdas.
  2. Evaluate the derived formula at every candidate. Assert the
     histogram equals the measured one EXACTLY:
     {18:1, 12:1, 11:4, 10:28, 8:22, 7:8, 6:60, 5:14, 4:230,
      3:48, 2:492, 1:25}.
     (This test is what exposed the d=3 census gap — the rho = 1
     diagonal members — before the correction, four candidates
     decoded to L > 0 while the formula returned 0.)
  3. The exact moment ledger of the cell as polynomials in p, and
     the corrected anchored census: 2104 members on 930 lambda
     points (d=3: 192 after the correction).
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

    def formula(la, lb):
        mem = set(anchored.get((la, lb), set()))
        for A, B, qv in tb:
            if A == la or B == lb:
                mem.add(qv)
        return len(mem)

    others = [j for j in range(16) if j not in (0, 8)]
    cands = set()
    for sub7 in itertools.combinations(others, 7):
        sub = (0, 8) + sub7
        xs = [D16[j] for j in sub]
        dinvs = []
        for j in range(9):
            d = 1
            for j2 in range(9):
                if j2 != j:
                    d = d * ((xs[j] - xs[j2]) % P) % P
            dinvs.append(pow(d, P - 2, P))
        sig1 = sum(xs) % P
        A1 = A2 = 0
        Bco = {}
        for j, i in enumerate(sub):
            wc = (sig1 - xs[j]) % P
            A1 = (A1 + w0[i] * dinvs[j]) % P
            A2 = (A2 - w0[i] * wc % P * dinvs[j]) % P
            if i in (0, 8):
                Bco[i] = (dinvs[j], (P - wc * dinvs[j] % P) % P)
        b1a, b2a = Bco[0]
        b1b, b2b = Bco[8]
        det = (b1a * b2b - b1b * b2a) % P
        if det == 0:
            continue
        di = pow(det, P - 2, P)
        la = ((P - A1) * b2b - (P - A2) % P * b1b) % P * di % P
        lb = (b1a * (P - A2) % P - b2a * (P - A1) % P) % P * di % P
        cands.add((la, lb))
    ok1 = len(cands) == 933

    from collections import Counter
    hist = Counter(formula(la, lb) for la, lb in cands)
    measured = {18: 1, 12: 1, 11: 4, 10: 28, 8: 22, 7: 8, 6: 60,
                5: 14, 4: 230, 3: 48, 2: 492, 1: 25}
    ok2 = dict(hist) == measured

    suma = sum(len(v) for v in anchored.values())
    ok3 = suma == 2104 and len(anchored) == 930
    suma2 = sum(len(v) ** 2 for v in anchored.values())
    cross = 0
    for (la, lb), mem in anchored.items():
        ell = len({qv for A, B, qv in tb if A == la or B == lb})
        cross += len(mem) * ell
    cA = Counter(A for A, B, q in tb)
    cB = Counter(B for A, B, q in tb)
    cAB = Counter((A, B) for A, B, q in tb)
    SA2 = sum(v * v for v in cA.values())
    SB2 = sum(v * v for v in cB.values())
    SAB2 = sum(v * v for v in cAB.values())
    TA = sum(cA[A] for A, B, q in tb)
    TB = sum(cB[B] for A, B, q in tb)
    c_lin = suma - 189
    c_quad = (suma2 + 2 * cross + 2 * 189 * 189 + SAB2
              - 2 * TA - 2 * TB)
    print(f"ledger: Sum L = 378 p + {c_lin};  "
          f"Sum L^2 = {SA2 + SB2} p + {c_quad}")

    checks = [("933 vote candidates regenerated", ok1),
              ("MASS CLOSURE: derived == measured histogram", ok2),
              ("anchored census 2104 on 930 points", ok3)]
    fails = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        fails += 0 if ok else 1
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
