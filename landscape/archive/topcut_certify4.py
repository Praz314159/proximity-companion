"""4-sparse exhaustive certification (planes in 3-dim ratio space).

For each support {i<j<l<m} (C(8,4) = 70 supports), certify

    max over ALL 4-sparse words b  of  |Z(b)|  <=  810 .

Coverage: words with b_m != 0 are normalized to b_m = -1, i.e.
    gamma*e_i + alpha*e_j + beta*e_l = e_m ,
enumerated over ALL (alpha, beta) in F_p^2 with all gamma read off at once:
  - sets with e_i != 0:  gamma = (e_m - alpha e_j - beta e_l)/e_i -> bincount
  - sets with e_i  = 0:  condition is gamma-free -> added to every gamma.
Words with b_m = 0 are (<=3)-sparse on {i,j,l}: certified in phase 4.
No stratified bookkeeping -> no double-count risk (lesson learned).

Transfer lemma: the exhaustive max at ONE good prime upper-bounds the
characteristic-0 max. Primary run p = 97 (fast; accident prime, so its
masses only overshoot char 0); corroboration at p = 113 on the top supports.
"""
import json
import time
from itertools import combinations

import numpy as np
import vanish

S_, R_ = 16, 8


def e_vec(vals, p):
    e = [1] + [0] * len(vals)
    for v in vals:
        for i in range(len(vals), 0, -1):
            e[i] = (e[i] + v * e[i - 1]) % p
    return e


def build(p):
    dom = list(vanish.subgroup(p, S_))
    subsets = list(combinations(range(S_), R_))
    V = np.zeros((len(subsets), 9), dtype=np.int64)
    for i, S in enumerate(subsets):
        V[i] = e_vec([dom[j] for j in range(16) if j not in S], p)
    return V


def support_max(V, sup, p):
    i, j, l, m = sup
    ei, ej, el, em = (V[:, c].copy() for c in sup)
    nz = ei != 0
    idx = np.where(nz)[0]
    z = np.where(~nz)[0]
    inv = np.array([pow(int(x), p - 2, p) for x in ei[idx]], dtype=np.int64)
    eji, eli, emi = ej[idx], el[idx], em[idx]
    ejz, elz, emz = ej[z], el[z], em[z]
    best = 0
    for a in range(p):
        t1 = (emi - a * eji) % p
        tz1 = (emz - a * ejz) % p
        for b in range(p):
            keys = ((t1 - b * eli) % p) * inv % p
            cnt = np.bincount(keys, minlength=p)
            extra = int(((tz1 - b * elz) % p == 0).sum())
            mm = int(cnt.max()) + extra
            if mm > best:
                best = mm
    return best


def main():
    out = {}
    for p, sups in [(97, None)]:
        V = build(p)
        allsup = list(combinations(range(1, 9), 4))
        t0 = time.time()
        res = {}
        gmax = (0, None)
        for k, sup in enumerate(allsup):
            mx = support_max(V, sup, p)
            res[sup] = mx
            if mx > gmax[0]:
                gmax = (mx, sup)
            if (k + 1) % 10 == 0:
                print(f"  p={p}: {k+1}/70 supports, running max {gmax[0]} "
                      f"({time.time()-t0:.0f}s)")
        top = sorted(res.items(), key=lambda kv: -kv[1])[:6]
        print(f"p = {p}: GLOBAL exhaustive 4-sparse max = {gmax[0]} at {gmax[1]}"
              f"  ({'<= 810 CERTIFIED' if gmax[0] <= 810 else 'EXCEEDS 810'})")
        for sup, mx in top:
            print(f"    supp {sup}: {mx}")
        out[p] = dict(max=gmax[0], arg=list(gmax[1]),
                      top={str(k): v for k, v in top})
        # corroborate top-5 supports at 113
        V2 = build(113)
        print("  corroboration at p = 113 (top-5 supports):")
        for sup, _ in top[:5]:
            mx = support_max(V2, sup, 113)
            print(f"    supp {sup}: {mx}")
            out.setdefault(113, {})[str(sup)] = mx
    with open("topcut_certify4.json", "w") as f:
        json.dump({str(k): v for k, v in out.items()}, f, indent=1)
    print("wrote topcut_certify4.json")


if __name__ == "__main__":
    main()
