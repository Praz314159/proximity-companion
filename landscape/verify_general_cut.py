"""Stage 48 — the general-word folded cut bound, measured
(thm:general-cut; notes sec:sbc-surgery. The dichotomy this battery
observed is now the PROVEN thm:cube-dichotomy — stage 51 — which
replaced the provisional halving lemma).

Battery verification at (16, r=8), exhaustive over all C(16,8)
subsets per word:

  1. Random syndromes (two): cuts EMPTY (generic words fire
     nothing at p ~ 2.1e9).
  2. The bucket word x^8: cut = exactly the 70 fiber-symmetric
     subsets (F = 4 only) — the pure even-channel extreme.
  3. The sign-flip: per-configuration section-zero counts obey the
     STRICT DICHOTOMY: 70 configurations at exactly 2^(h-1), 20 at
     the full 2^h (joint folded incidences, Phi(D') = 0), zero
     strictly between — sharper than lem:halving requires.
  4. Strata totals reproduce the stage-46 cut census
     {0:16, 1:88, 2:152, 3:192, 4:13}.
"""
import itertools
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), ".."))
import vanish  # noqa: E402

P = 2130706433


def cut_config_census(w, D16):
    per = {}
    strata = Counter()
    for sub in itertools.combinations(range(16), 8):
        xs = [D16[j] for j in sub]
        c7 = 0
        for j, i in enumerate(sub):
            d = 1
            for j2 in range(8):
                if j2 != j:
                    d = d * ((xs[j] - xs[j2]) % P) % P
            c7 = (c7 + w[i] * pow(d, P - 2, P)) % P
        fire = (c7 % P) == 0
        infib = tuple(j for j in range(8)
                      if j in sub and j + 8 in sub)
        halffib = tuple(j for j in range(8)
                        if (j in sub) != (j + 8 in sub))
        key = (infib, halffib)
        if key not in per:
            per[key] = 0
        if fire:
            per[key] += 1
            strata[len(infib)] += 1
    return per, strata


def main():
    vs = vanish.VsSpace(P, 16, 7)
    D16 = vs.domain()
    random.seed(11)

    w1 = [random.randrange(P) for _ in range(16)]
    w2 = [random.randrange(P) for _ in range(16)]
    _, s1 = cut_config_census(w1, D16)
    _, s2 = cut_config_census(w2, D16)
    ok1 = not s1 and not s2

    wb = [pow(x, 8, P) for x in D16]
    _, sb = cut_config_census(wb, D16)
    ok2 = dict(sb) == {4: 70}

    w = [(pow(x, 7, P) + pow(x, 15, P)) % P for x in D16]
    w[0] = (w[0] - 4) % P
    w[8] = (w[8] + 4) % P
    per, ss = cut_config_census(w, D16)
    ok3 = dict(ss) == {0: 16, 1: 88, 2: 152, 3: 192, 4: 13}
    half = full = between = 0
    for (infib, halffib), z in per.items():
        h = len(halffib)
        if h == 0 or z == 0:
            continue
        if z == 2 ** h:
            full += 1
        elif z == 2 ** (h - 1):
            half += 1
        elif z > 2 ** (h - 1):
            between += 1
    ok4 = half == 70 and full == 20 and between == 0

    checks = [("random syndromes: empty cuts", ok1),
              ("bucket x^8: pure F=4 cut of 70", ok2),
              ("sign-flip strata reproduce stage-46 census", ok3),
              ("dichotomy: 70 at half, 20 at full, 0 between",
               ok4)]
    fails = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        fails += 0 if ok else 1
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
