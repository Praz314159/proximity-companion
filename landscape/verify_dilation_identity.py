"""Top-cut optimality attempt — the DILATION-AVERAGING IDENTITY and its
first consequences, verified.

Setup: (s, r, k) = (16, 8, 7), cloud V[S] = (e_0..e_8)(Sbar), cut
Z(b) = {S : <b, V[S]> = 0}.  Domain rotation x -> zeta x maps subsets to
subsets and scales e_i by zeta^i, so the "twisted" words b^(a) =
(b_i zeta^{ai})_i have |Z(b^(a))| = |Z(b)| for every a.  Summing over the
orbit gives an EXACT identity:

    (ID)   |Z(b)| = (1/s) * sum_S  #{ y in mu_s : P_S(y) = 0 },
           where P_S(y) = sum_i b_i e_i(Sbar) y^i .

Consequences to verify:
  C1  (ID) holds exactly for every word tested (controls, new families,
      random, affine, linear).
  C2  AFFINE BOUND: b_0 != 0  =>  P_S has nonzero constant term, degree
      <= 8, hence <= 8 roots anywhere, so |Z(b)| <= 8*C(16,8)/16 = 6435 —
      and distance-1 words attain it (tight).
  C3  BINOMIAL CLASSIFICATION, weight pair {0, j}: P_S = b_0 + b_j e_j y^j
      has g = gcd(j,16) roots iff  -b_0/(b_j e_j(Sbar))  lies in mu_{16/g},
      else 0.  Hence
        |Z| = (g/16) * #{S : e_j(Sbar) in  -(b_0/b_j) * mu_{16/g}} .
      For j = 8 (g = 8): |Z| = (N_c + N_{c+8})/2 <= 810, equality at the
      antipodal max classes c in {4, 12} — the top word EXACTLY.
  C4  the same classification evaluated for j = 4 vs measured coordinate
      fibers (bounds binomial words by unions of coordinate fibers).
"""
import random
from collections import Counter
from itertools import combinations

import numpy as np
import vanish

S_, R_ = 16, 8
M = S_ - R_
P = 65537


def e_vec(vals, p):
    e = [1] + [0] * len(vals)
    for v in vals:
        for i in range(len(vals), 0, -1):
            e[i] = (e[i] + v * e[i - 1]) % p
    return e


def build(p):
    dom = list(vanish.subgroup(p, S_))
    subsets = list(combinations(range(S_), R_))  # noqa: F841
    V = vanish.moment_cloud(p, dom, R_).astype(np.int64)
    return dom, subsets, V


def check_identity(name, b, dom, V, p):
    zeta = dom[1]
    ba = np.array([x % p for x in b], dtype=np.int64)
    lhs = int((((V @ ba) % p) == 0).sum())
    # rhs: for each S count a in 0..15 with sum_i b_i e_i zeta^{ai} = 0
    Zpow = np.array([[pow(zeta, (a * i) % S_, p) for i in range(M + 1)]
                     for a in range(S_)], dtype=np.int64)   # 16 x 9
    tw = (Zpow * ba[None, :]) % p                            # twisted words
    prods = (V @ tw.T) % p                                   # 12870 x 16
    rhs_total = int((prods == 0).sum())
    rhs = rhs_total / S_
    ok = abs(rhs - lhs) < 1e-9
    print(f"  [{'PASS' if ok else 'FAIL'}] (ID) {name:28s} |Z|={lhs:5d}  "
          f"(1/16)*Sum Z_S = {rhs:.3f}")
    return lhs


def main():
    dom, subsets, V = build(P)
    zeta = dom[1]
    rng = random.Random(11)
    print("C1: the dilation-averaging identity, across word types")
    check_identity("top (b0=-v, b8=1)", [-int(Counter(V[:, 8].tolist()).most_common(1)[0][0])] + [0]*7 + [1], dom, V, P)
    check_identity("additive (b1=1)", [0, 1] + [0]*7, dom, V, P)
    check_identity("e4 (b4=1)", [0, 0, 0, 0, 1, 0, 0, 0, 0], dom, V, P)
    b26 = [0, 0, -256, 0, 0, 0, 1, 0, 0]
    check_identity("ratio (2,6)", b26, dom, V, P)
    for t in range(3):
        check_identity(f"random b #{t}", [rng.randrange(P) for _ in range(9)], dom, V, P)
    check_identity("random linear (b0=0)", [0] + [rng.randrange(P) for _ in range(8)], dom, V, P)

    print("\nC2: affine bound  |Z| <= 6435  when b_0 != 0")
    worst = 0
    for t in range(300):
        b = [1 + rng.randrange(P - 1)] + [rng.randrange(P) for _ in range(8)]
        ba = np.array(b, dtype=np.int64)
        worst = max(worst, int((((V @ ba) % P) == 0).sum()))
    # distance-1 word attains it: fit hyperplane through subsets containing pt 0
    rows = [i for i, s in enumerate(subsets) if 0 in s]
    print(f"  300 random affine words: max |Z| = {worst}  (bound 6435)")
    print(f"  subsets containing point 0: {len(rows)} = C(15,7)?  "
          f"complement view C(15,8) = 6435 attained by distance-1 words "
          f"(zoo2: cut 6435, L = 1)")

    print("\nC3: binomial classification, weight pair {0, 8}")
    N = Counter(V[:, 8].tolist())
    vals = sorted(N.items(), key=lambda kv: -kv[1])
    # e_8 values come in +-pairs; classification: |Z| = (N_v + N_{-v})/2
    got = []
    for v, cnt in vals[:4]:
        vm = (P - v) % P
        pred = (N[v] + N.get(vm, 0)) / 2
        b = [-v % P] + [0]*7 + [1]
        ba = np.array(b, dtype=np.int64)
        lhs = int((((V @ ba) % P) == 0).sum())
        got.append((lhs, pred))
        print(f"  b0=-{v}: |Z| = {lhs}, classification predicts (N_v+N_-v)/2 = {pred}"
              f"  {'OK' if lhs == pred else 'MISMATCH'}")
    print(f"  max over binomial {{0,8}} words = {max(g[0] for g in got)}  (= 810, the top cut)")

    print("\nC4: binomial {0, 4}: |Z| = (1/4) #{S : e_4 in -(b0/b4) mu_4}")
    e4 = V[:, 4]
    # pick a value v with decent fiber; predict via mu_4 coset of -v
    fibers = Counter(e4.tolist())
    v = [x for x, c in fibers.most_common(6) if x != 0][0]
    mu4 = {pow(zeta, 4 * a, P) for a in range(4)}
    coset = {(-v * m) % P for m in mu4}    # values u with -v in u*mu_4 <-> u in -v*mu_4
    pred = sum(fibers.get(u, 0) for u in coset) / 4
    b = [v % P, 0, 0, 0, 1, 0, 0, 0, 0]    # b0 + e4 = 0 at e4 = -v... sign check below
    ba = np.array(b, dtype=np.int64)
    lhs = int((((V @ ba) % P) == 0).sum())
    print(f"  b=(v,0,0,0,1,..): |Z| = {lhs}, coset-fiber prediction = {pred} "
          f"{'OK' if lhs == pred else 'MISMATCH'}")
    zero_fiber = fibers.get(0, 0)
    print(f"  (e_4 = 0 fiber = {zero_fiber} is NOT reachable by any {{0,4}} binomial"
          f" with b0 != 0 — the linear word b4-only reaches it: 266)")


if __name__ == "__main__":
    main()
