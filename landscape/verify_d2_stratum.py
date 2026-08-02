"""Stage 38 — the d=2 anchored stratum (prop:d2-stratum,
notes sec:even-channel).

At (16,7,9), gamma = 1, standard prime: enumerate the full d=2
stratum from the closed form — pair {y1,y2}, free quadratic
Q = y^2 - beta*y + 1/(y1*y2), even factor l = c0 + c1*y; each
choice of 3 interference hits gives a 3x3 LINEAR solve (the
condition l(w) = eps*Q(w)/sqrt(w) is linear in (c0, c1, beta)
simultaneously). Asserts:

  1. 1680 configurations, 0 singular systems.
  2. 1080 distinct members: 976 x (3,3) + 104 x (3,4); witness
     multiplicity == C(u,3).
  3. 502 lambda points stacking 44x4 + 446x2 + 12x1.
  4. No member at the sign-flip lambda (its (3,3)-profile sector is
     asymmetric TYPE-B, not anchored — rem:taxonomy).
  5. Exhaustive decode at the heaviest stack contains all predicted
     members.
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

    def solve3(rows, rhs):
        M = [r[:] + [v] for r, v in zip(rows, rhs)]
        for col in range(3):
            piv = next((r for r in range(col, 3)
                        if M[r][col] % P), None)
            if piv is None:
                return None
            M[col], M[piv] = M[piv], M[col]
            iv = inv(M[col][col])
            M[col] = [v * iv % P for v in M[col]]
            for r in range(3):
                if r != col and M[r][col]:
                    f = M[r][col]
                    M[r] = [(a - f * b) % P
                            for a, b in zip(M[r], M[col])]
        return [M[r][3] for r in range(3)]

    members = {}
    nsing = 0
    for pair in itertools.combinations(D8[1:], 2):
        y1, y2 = pair
        delta = inv(y1 * y2 % P)
        Wf = [y for y in D8 if y != 1 and y not in pair]
        for H in itertools.combinations(Wf, 3):
            for xs in itertools.product(*[SQRT[w] for w in H]):
                sol = solve3(
                    [[1, w, x] for w, x in zip(H, xs)],
                    [x * ((w * w + delta) % P) % P * inv(w) % P
                     for w, x in zip(H, xs)])
                if sol is None:
                    nsing += 1
                    continue
                c0, c1, beta = sol
                Q = {y: (y * y - beta * y + delta) % P for y in D8}
                qE = {y: (c0 + c1 * y) % P * ((y - y1) % P) % P
                      * ((y - y2) % P) % P for y in D8}
                qO = {y: (T8[y] - ((y - y1) % P)
                          * ((y - y2) % P) % P * Q[y] % P
                          * inv(y) % P) % P for y in D8}
                nuE = qE[1]
                phi1 = (((1 - y1) % P) * ((1 - y2) % P) % P
                        * Q[1] % P)
                nuO = (P - phi1) % P
                la = (nuE + nuO) % P
                lb = (nuE - nuO) % P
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
                if d == 3 and 2 * d + u >= 9:
                    members.setdefault((la, lb, qv), []).append(H)
    ok1 = nsing == 0

    profs = Counter()
    lam = Counter()
    ok_mult = True
    for (la, lb, qv), wits in members.items():
        w = w0[:]
        w[0] = (w[0] + la) % P
        w[8] = (w[8] + lb) % P
        agr = [j for j in range(16) if qv[j] == w[j]]
        d = sum(1 for j in range(8) if j in agr and (j + 8) in agr)
        u = sum(1 for j in range(8)
                if (j in agr) != ((j + 8) in agr))
        profs[(d, u)] += 1
        lam[(la, lb)] += 1
        if len(wits) != {3: 1, 4: 4}.get(u, -1):
            ok_mult = False
    ok2 = (len(members) == 1080 and ok_mult
           and profs == Counter({(3, 3): 976, (3, 4): 104}))
    ok3 = (len(lam) == 502 and Counter(lam.values())
           == Counter({4: 44, 2: 446, 1: 12}))
    ok4 = ((P - 4) % P, 4) not in lam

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
    ok5 = pred <= fps

    checks = [("1680 configs, 0 singular", ok1),
              ("1080 members = 976x(3,3) + 104x(3,4), mult=C(u,3)",
               ok2),
              ("502 lambda points, 44x4 + 446x2 + 12x1", ok3),
              ("no anchored d=2 member at sign-flip lambda", ok4),
              ("heaviest stack present in exhaustive decode", ok5)]
    fails = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        fails += 0 if ok else 1
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
