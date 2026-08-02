"""Stage 47 — the special-shell bound at (16,7,9), proven
(thm:special-shell-s16, notes sec:sbc-surgery).

  1. Classification of the sign-flip's 48 special-shell objects:
     10 (+spike escaped/doubled-root) + 10 (-spike) + 28
     (near-anchored) = 48; the 8 both-spike (b)-solutions are
     members (the asymmetric type-B eight).
  2. The (b)-value map: maximal nondegenerate fiber M7 = 18,
     attained AT v = 4 (the extremizer's value; fiber at 4 =
     10 shell + 8 members = 18 = L_max).
  3. The (c)-compatibility arrangement (3003 lines): maximal
     nondegenerate concurrency M6 = 136, attained AT (4,4) — the
     sign-flip point.
  4. The bound: Delta <= 2*M7 + M6 = 172 <= 10*L_max for every
     nondegenerate lambda; at the extremizer Delta = 48.
"""
import itertools
import math
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), ".."))
import vanish  # noqa: E402

P = 2130706433


def main():
    vs = vanish.VsSpace(P, 16, 7)
    D16 = vs.domain()
    NONREAL = [D16[j] for j in range(16) if j not in (0, 8)]
    NRSET = set(NONREAL)

    def inv(a):
        return pow(a, P - 2, P)

    bplus = bminus = bboth = 0
    fib = Counter()
    for S7 in itertools.combinations(NONREAL, 7):
        pr = 1
        for r in S7:
            pr = pr * r % P
        rho = inv(pr)
        if rho in NRSET and rho not in S7:
            continue
        p1 = (1 - rho) % P
        pm1 = (P - 1 - rho) % P
        for r in S7:
            p1 = p1 * ((1 - r) % P) % P
            pm1 = pm1 * ((P - 1 - r) % P) % P
        fib[p1] += 1
        c1 = p1 == 4
        c2 = pm1 == 4
        if c1 and c2:
            bboth += 1
        elif c1:
            bplus += 1
        elif c2:
            bminus += 1
    M7 = max(v for k, v in fib.items() if k != 0)
    ok1 = bplus == 10 and bminus == 10 and bboth == 8
    ok2 = M7 == 18 and fib[4] == 18

    ccount = 0
    lines = []
    for S6 in itertools.combinations(NONREAL, 6):
        pr = 1
        for r in S6:
            pr = pr * r % P
        b0 = inv(pr)
        P1 = 1
        Pm1 = 1
        for r in S6:
            P1 = P1 * ((1 - r) % P) % P
            Pm1 = Pm1 * ((P - 1 - r) % P) % P
        lines.append((inv(P1), inv(Pm1), 2 * (1 + b0) % P))
        a1 = (4 * inv(P1) - 1 - b0) % P
        a2 = (1 + b0 - 4 * inv(Pm1)) % P
        if a1 != a2:
            continue
        a = a1
        extra = any(z not in S6
                    and (z * z + a * z + b0) % P == 0
                    for z in NONREAL)
        if not extra:
            ccount += 1
    ok3 = ccount == 28 and bplus + bminus + ccount == 48

    pts = Counter()
    n = len(lines)
    for i in range(n):
        a1, b1, c1 = lines[i]
        for j in range(i + 1, n):
            a2, b2, c2 = lines[j]
            det = (a1 * b2 - a2 * b1) % P
            if det == 0:
                continue
            di = inv(det)
            v1 = (c1 * b2 - c2 * b1) % P * di % P
            v2 = (a1 * c2 - a2 * c1) % P * di % P
            pts[(v1, v2)] += 1
    nz = {k: v for k, v in pts.items() if k != (0, 0)}
    (vv, npairs) = max(nz.items(), key=lambda kv: kv[1])
    M6 = int((1 + math.isqrt(1 + 8 * npairs)) // 2)
    ok4 = vv == (4, 4) and M6 == 136
    ok5 = 2 * M7 + M6 == 172 and 172 <= 10 * 18

    checks = [("classification 10 + 10 + 28 = 48; both-spike = 8 "
               "members", ok1 and ok3),
              ("M7 = 18 attained at v = 4 (= L_max)", ok2),
              ("M6 = 136 attained at (4,4)", ok4),
              ("bound: Delta <= 2*18 + 136 = 172 <= 10 L_max",
               ok5)]
    fails = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        fails += 0 if ok else 1
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
