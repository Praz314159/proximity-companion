"""Stage 43 — the five spectra at (16,7,9), all derived and closed
(thm:tier-law-s16 completed; notes sec:iso-lemma).

Runs the gamma-generic ladder + type-B + closure pipeline at one
representative per non-rational ord-class (cells 8, 4, 2, 1 = ord
2, 4, 8, 16; the rational class is stage 41) and asserts:

  1. Zero singular ladder systems at every class (the special-class
     degeneracy risk did not materialize — e.g. gamma = -1, where
     the folded top word has structural zeros on mu_4).
  2. MASS CLOSURE at every class: the derived formula reproduces the
     independently measured tier histogram (s16_analog) exactly.

With stage 41 this completes the derivation of all five spectra:
the tier law at s=16 holds with every spectrum explicit.
Census: anchored members 2104/2112/2132/2112/2116 on
930/1398/1440/1446/1440 lambda-points for ord 1/2/4/8/16 (equal
mass, thinner spread at higher order — the skeleton concentration
principle at census level); type-B 189/188/185/188/188.

Runtime ~15 min (pure Python; the closure is the gate).
"""
import itertools
import json
from collections import Counter, defaultdict

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import vanish

P = 2130706433
vs = vanish.VsSpace(P, 16, 7)
D16 = vs.domain()
D8 = [D16[2 * j] for j in range(8)]
SQRT = defaultdict(list)
for j in range(16):
    SQRT[D16[2 * j % 16]].append(D16[j])
NONREAL = [D16[j] for j in range(16) if j not in (0, 8)]


def inv(a):
    return pow(a, P - 2, P)


def solveN(rows, rhs):
    n = len(rows)
    M = [r[:] + [v] for r, v in zip(rows, rhs)]
    for col in range(n):
        piv = next((r for r in range(col, n) if M[r][col] % P), None)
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


def run_class(gamma):
    T8 = {y: (pow(y, 3, P) + gamma * pow(y, 7, P)) % P for y in D8}
    w0 = [(pow(x, 7, P) + gamma * pow(x, 15, P)) % P for x in D16]
    anchored = defaultdict(set)
    stats = Counter()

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
        else:
            stats['degenerate'] += 1

    # d=3
    for sh in itertools.combinations(D8[1:], 3):
        y1, y2, y3 = sh
        rho = gamma * inv(y1 * y2 % P * y3 % P) % P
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
        for ys in D8:
            if ys in used:
                continue
            den = 1
            for yi in sh:
                den = den * ((ys - yi) % P) % P
            Ost = (T8[ys] - qO[ys]) % P
            for xs in SQRT[ys]:
                c = xs * Ost % P * inv(den) % P
                qE = {y: c * ((y - y1) % P) % P
                      * ((y - y2) % P) % P * ((y - y3) % P) % P
                      for y in D8}
                emit((qE[1] + nuO) % P, (qE[1] - nuO) % P,
                     qE, qO, 4)

    # d=2
    for pair in itertools.combinations(D8[1:], 2):
        y1, y2 = pair
        delta = gamma * inv(y1 * y2 % P) % P
        Wff = [y for y in D8 if y != 1 and y not in pair]
        for H in itertools.combinations(Wff, 3):
            for xs in itertools.product(*[SQRT[w] for w in H]):
                sol = solveN(
                    [[1, w, x] for w, x in zip(H, xs)],
                    [x * ((w * w + delta) % P) % P * inv(w) % P
                     for w, x in zip(H, xs)])
                if sol is None:
                    stats['singular'] += 1
                    continue
                c0, c1, beta = sol
                Q = {y: (y * y - beta * y + delta) % P for y in D8}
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
        c3 = (P - gamma * inv(y1) % P) % P
        Wff = [y for y in D8 if y != 1 and y != y1]
        for H in itertools.combinations(Wff, 5):
            for xs in itertools.product(*[SQRT[w] for w in H]):
                rows = [[1, w, w * w % P, (P - x * w % P) % P,
                         (P - x) % P] for w, x in zip(H, xs)]
                rhs = [x * ((pow(w, 3, P) + c3) % P) % P
                       * inv(w) % P for w, x in zip(H, xs)]
                sol = solveN(rows, rhs)
                if sol is None:
                    stats['singular'] += 1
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
    for xs in itertools.product(*[SQRT[w] for w in D8[1:]]):
        rows = []
        rhs = []
        for w, x in zip(D8[1:], xs):
            rows.append([1, w, w * w % P, pow(w, 3, P),
                         x, x * w % P, x * w % P * w % P])
            rhs.append(x * ((pow(w, 4, P) + gamma) % P) % P
                       * inv(w) % P)
        sol = solveN(rows, rhs)
        if sol is None:
            stats['singular'] += 1
            continue
        e0, e1c, e2c, e3c, c0, c1, c2 = sol
        qE = {y: (e0 + e1c * y + e2c * y % P * y
                  + e3c * pow(y, 3, P)) % P for y in D8}
        qO = {y: (c0 + c1 * y + c2 * y % P * y) % P for y in D8}
        nuO = (P - ((1 + gamma) % P - qO[1]) % P) % P
        emit((qE[1] + nuO) % P, (qE[1] - nuO) % P, qE, qO, 1)

    # type-B
    tb = []
    for R in itertools.combinations(NONREAL, 8):
        pr = 1
        for r in R:
            pr = pr * r % P
        if pr != gamma:
            continue
        qv = []
        for j in range(16):
            x = D16[j]
            phi = 1
            for r in R:
                phi = phi * ((x - r) % P) % P
            qv.append((w0[j] if False else
                       ((pow(x, 7, P) + gamma * pow(x, 15, P)) % P
                        - phi * inv(x)) % P))
        p1 = 1
        pm1 = 1
        for r in R:
            p1 = p1 * ((1 - r) % P) % P
            pm1 = pm1 * ((P - 1 - r) % P) % P
        tb.append(((P - p1) % P, pm1, tuple(qv)))

    def formula(la, lb):
        mem = set(anchored.get((la, lb), set()))
        for A, B, qv in tb:
            if A == la or B == lb:
                mem.add(qv)
        return len(mem)

    # vote candidates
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

    hist = Counter(formula(la, lb) for la, lb in cands)
    return {
        "anchored_members": sum(len(v) for v in anchored.values()),
        "anchored_points": len(anchored),
        "singular": stats['singular'],
        "typeB": len(tb),
        "candidates": len(cands),
        "derived_hist": dict(hist)}


measured = json.load(open(os.path.join(
    HERE, '..', 'data', 'resonance-spectrum-sweep',
    's16_analog.json')))
out = {}
for k in ("8", "4", "2", "1"):
    gamma = D16[int(k)]
    r = run_class(gamma)
    mh = {int(t): n for t, n in measured[k]['tier_hist'].items()}
    dh = {int(t): n for t, n in r['derived_hist'].items()}
    r['measured_hist'] = mh
    r['closure'] = (dh == mh)
    out[k] = r
    print(f"cell {k} (ord {measured[k]['ord']}): "
          f"anchored {r['anchored_members']} on "
          f"{r['anchored_points']} pts, singular {r['singular']}, "
          f"typeB {r['typeB']}, candidates {r['candidates']}, "
          f"CLOSURE: {r['closure']}", flush=True)
    if not r['closure']:
        diff = {t: (dh.get(t, 0), mh.get(t, 0))
                for t in sorted(set(dh) | set(mh), reverse=True)
                if dh.get(t, 0) != mh.get(t, 0)}
        print(f"   mismatches (derived, measured): {diff}",
              flush=True)
json.dump(out, open(os.path.join(
    HERE, '..', 'data', 'cell-spectrum-gamma1',
    'four_classes.json'), 'w'), indent=1)
fails = sum(1 for r in out.values()
            if not r['closure'] or r['singular'])
print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
import sys
sys.exit(0 if fails == 0 else 1)
