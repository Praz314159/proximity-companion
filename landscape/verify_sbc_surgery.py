"""Stage 46 — the folded comparison evaluated: conj:sbc refuted as
stated; the cut decomposition + special-shell data
(notes sec:sbc-surgery).

  1. s=16 sign-flip cut strata (exhaustive, C(16,8) subsets):
     Z_r^(F) = {0:16, 1:88, 2:152, 3:192, 4:13}, total 461;
     decomposition: generic shell 179 (189 root sets minus the 10
     on the word's lines) + member subsets 234 (16*C(9,8) +
     2*C(10,8)) + SPECIAL SHELL Delta = 48 = 2.7 L.
  2. SBC left side, exact: s=16: ~121.75; s=32 (measured strata):
     564,257 -- versus folded list maxima 18 (ratio 31,348) or
     folded max-cut scale ~3074 (ratio 184): the 2^{o(s)} slop
     cannot close a 2^{s/2}-growing ratio. Refutation certified at
     the data level.
  3. Special-shell record: Delta(16) = 48 = 2.7 L; Delta(32) =
     23,752 = 8.9 L (from stage 45 data) -- polynomial growth,
     supporting conj:special-shell.
"""
import itertools
import json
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
    w = [(pow(x, 7, P) + pow(x, 15, P)) % P for x in D16]
    w[0] = (w[0] - 4) % P
    w[8] = (w[8] + 4) % P
    strata = Counter()
    for sub in itertools.combinations(range(16), 8):
        xs = [D16[j] for j in sub]
        dinvs = []
        for j in range(8):
            d = 1
            for j2 in range(8):
                if j2 != j:
                    d = d * ((xs[j] - xs[j2]) % P) % P
            dinvs.append(pow(d, P - 2, P))
        c7 = sum(w[i] * dinvs[j] for j, i in enumerate(sub)) % P
        if c7:
            continue
        F = sum(1 for j in range(8) if j in sub and (j + 8) in sub)
        strata[F] += 1
    total = sum(strata.values())
    ok1 = (dict(strata) == {0: 16, 1: 88, 2: 152, 3: 192, 4: 13}
           and total == 461)
    delta16 = total - (179 + 234)
    ok2 = delta16 == 48

    lhs16 = sum(strata[F] / (9 - 2 * F) for F in strata)
    Zr32 = [0, 8896, 179136, 973376, 1828384, 1273776, 333536,
            27204, 499]
    lhs32 = sum(Zr32[F] / (17 - 2 * F) for F in range(1, 9))
    ok3 = abs(lhs16 - 121.75) < 0.1 and abs(lhs32 - 564257) < 1
    ok4 = lhs32 / 18 > 3e4 and lhs32 / 3074 > 180

    checks = [("s16 cut strata + total 461", ok1),
              ("special shell Delta(16) = 48 = 2.7 L", ok2),
              ("SBC LHS exact: 121.75 (s16), 564,257 (s32)", ok3),
              ("refutation ratios: >3e4 vs lists, >180 vs cuts",
               ok4)]
    fails = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        fails += 0 if ok else 1
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
