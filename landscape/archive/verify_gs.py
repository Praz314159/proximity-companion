"""Test the generating-rule hypothesis for the extremal design.

HYPOTHESIS (from the invariants): the design is a GRAHAM-SLOANE class in
exponent space — index the domain mu_s by discrete log (dom[i] = zeta^i);
then the agreement sets are exactly

    { T subset Z_s, |T| = t :  sum_{i in T} i  ==  c  (mod s) }

for one fixed c. In field language: the PRODUCT of the agreement set,
prod_{x in A} x = zeta^c, is FROZEN — the top elementary symmetric function
e_t(A), a multiplicative invariant valued in mu_s (s values, p-free), unlike
the additive e_1 (p values) that the whole bucket program froze.

Predicted consequences (all checked here):
  1. every edge of the extracted designs has the same exponent sum mod 16
  2. class counts: N_c(16,8) has max 810 at c in {4,12}; N_c(16,9) max 715
     (= C(16,9)/16) — matching BOTH measured carrying capacities
  3. the (16,8,9) extremizer's design is also a frozen-product class
  4. OUT-OF-SAMPLE: on a TRUE mu_15 domain (p=31), the same rule predicts
     K(15,6,7) = max_c N_c(15,7) ~ 429 — NOT the 405 measured on the
     16-point domain minus a point (whose link count is 405). Sharp test.
"""
import json
from itertools import combinations

import numpy as np
import vanish
import trajectories as T


def class_counts(n, t):
    """N_c = #{t-subsets of Z_n with sum == c mod n} by DP."""
    dp = np.zeros((t + 1, n), dtype=np.int64)
    dp[0][0] = 1
    for a in range(n):
        for j in range(min(a + 1, t), 0, -1):
            dp[j] = dp[j] + np.roll(dp[j - 1], a)
    return dp[t]


def edge_sums(masks, n=16):
    return sorted({sum(i for i in range(n) if m >> i & 1) % n for m in masks})


if __name__ == "__main__":
    # ---- 1. frozen exponent-sum on the extracted (16,7,8) designs ----------
    H = json.load(open("design_extract.json"))
    for name, h in H.items():
        sums = edge_sums(h["masks"])
        print(f"design {name} (p={h['p']}): exponent sums mod 16 = {sums} "
              f"{'FROZEN' if len(sums) == 1 else 'NOT frozen'}")

    # ---- 2. class counts vs measured carrying capacities -------------------
    N8 = class_counts(16, 8)
    N9 = class_counts(16, 9)
    print(f"\nN_c(16,8): max={N8.max()} at c={list(np.where(N8 == N8.max())[0])}"
          f"  (measured K(16,7,8) = 810);  all: {list(N8)}")
    print(f"N_c(16,9): max={N9.max()} at c={list(np.where(N9 == N9.max())[0])}"
          f"  (measured K(16,8,9) = 715; C(16,9)/16 = {11440 // 16})")

    # ---- 3. the (16,8,9) extremizer is also a frozen-product class ---------
    p = 257
    dom = list(vanish.subgroup(p, 16))
    best = None
    for sd in range(12):
        sw = T.pencil_seed(p, dom, 8, 4, np.random.default_rng(sd))
        w, steps = T.greedy_traj(p, dom, 8, 9, sw)
        if best is None or steps[-1]["L"] > best[1]:
            best = (w, steps[-1]["L"])
    w, L = best
    members = vanish.list_decode(p, dom, 8, w, 9)
    P = np.array(members, dtype=np.int64)
    agree = P == np.array(w, dtype=np.int64)[None, :]
    sums = sorted({int((np.where(row)[0]).sum() % 16) for row in agree})
    sizes = sorted({int(row.sum()) for row in agree})
    print(f"\n(16,8,9) extremizer at p=257: L={L}, edge sizes={sizes}, "
          f"exponent sums mod 16 = {sums} "
          f"{'FROZEN' if len(sums) == 1 else 'NOT frozen'}")

    # ---- 4. out-of-sample: true mu_15 (p=31) --------------------------------
    N7_15 = class_counts(15, 7)
    pred = int(N7_15.max())
    print(f"\nmu_15 prediction: N_c(15,7) max = {pred} at "
          f"c={list(np.where(N7_15 == N7_15.max())[0])} "
          f"(vs 405 on the mu_16-minus-a-point domain)")
    p15 = 31
    dom15 = list(vanish.subgroup(p15, 15))
    bestL = 0
    for sd in range(12):
        sw = T.pencil_seed(p15, dom15, 6, 5, np.random.default_rng(sd))
        w15, steps = T.greedy_traj(p15, dom15, 6, 7, sw)
        bestL = max(bestL, steps[-1]["L"])
    print(f"measured K(mu_15 in F_31, k=6, t=7) = {bestL}  "
          f"[prediction {pred}; mu16-link value 405]")
    # replicate at a second mu_15 prime for p-independence
    p15b = 61
    dom15b = list(vanish.subgroup(p15b, 15))
    bestLb = 0
    for sd in range(12):
        sw = T.pencil_seed(p15b, dom15b, 6, 5, np.random.default_rng(sd))
        w15b, steps = T.greedy_traj(p15b, dom15b, 6, 7, sw)
        bestLb = max(bestLb, steps[-1]["L"])
    print(f"measured K(mu_15 in F_61, k=6, t=7) = {bestLb}")
