"""Stage 26 — the q-axis census: depth sweep of the coordinate zoo across s.

The first systematic depth data in the program (everything before this was
curated cells). For each even s (r = s/2, k = r-1), ~6 primes (3 small,
3 large), decode:

  - every coordinate word x^{k+j}, j = 1..r-1,
  - the fold-ladder word w(x) = wh(x^2) where wh is the top word of the
    folded cell (mu_{s/2}, r' = ceil(k/2)+1) at its best class (s = 0 mod 4
    only),

at every agreement t = r .. r + q_max, q_max = min(3, floor(0.7071 s) - r)
(the beyond-Johnson strip; at rate 1/2 the strip is q <= ~0.21 s).

Analytic targets: q-decay per family (do any coordinate families carry
depth anywhere in (s, p)?), the fold-ladder series across s (pre-registered:
L at the aligned cell t = 2r' equals the folded top class N_max(s/2, r')),
and depth accidents (primes where depth jumps).

Output: census_zoo_depth.json rows {s, p, word, j, t, L}.
"""
import json
import sys
import time
from math import comb

import vanish

from census_zoo_scaling import is_prime, primes_for


def class_counts(s2, r2):
    """N_c(s2, r2): subsets of Z_s2, size r2, by sum mod s2 (DP)."""
    dp = [[0] * s2 for _ in range(r2 + 1)]
    dp[0][0] = 1
    for x in range(s2):
        for m in range(min(x + 1, r2), 0, -1):
            for c in range(s2):
                if dp[m - 1][c]:
                    dp[m][(c + x) % s2] += dp[m - 1][c]
    return dp[r2]


def fold_ladder_word(p, s):
    """Compose the folded top word up: w(x) = wh(x^2) on mu_s."""
    s2, k = s // 2, s // 2 - 1
    r2 = (k + 1) // 2 + 1 if k % 2 else k // 2 + 1   # ceil(k/2) + 1
    N = class_counts(s2, r2)
    c_star = max(range(s2), key=lambda c: N[c])
    dom2 = list(vanish.subgroup(p, s2))
    wh = list(vanish.top_word(p, s2, r2, c_star))
    val = {int(x): int(v) for x, v in zip(dom2, wh)}
    dom = list(vanish.subgroup(p, s))
    return [val[int(x) * int(x) % p] for x in dom], N[c_star]


def main(s_list):
    out = []
    for s in s_list:
        r, k = s // 2, s // 2 - 1
        small, large = primes_for(s, n_large=3)
        primes = small[:3] + large
        q_max = min(3, int(0.7071 * s) - r)
        t0 = time.time()
        for p in primes:
            dom = list(vanish.subgroup(p, s))
            words = [(f"x^{k+j}", j, [pow(int(x), k + j, p) for x in dom])
                     for j in range(1, r)]
            if s % 4 == 0:
                wl, pred = fold_ladder_word(p, s)
                words.append(("fold_ladder", None, wl))
            for name, j, w in words:
                for t in range(r, r + q_max + 1):
                    L = len(vanish.list_decode(p, dom, k, w, t))
                    out.append({"s": s, "p": p, "word": name, "j": j,
                                "t": t, "L": L})
        lad = {(row["t"], row["p"]): row["L"] for row in out
               if row["s"] == s and row["word"] == "fold_ladder"}
        print(f"s={s}: {len(primes)} primes, q<= {q_max}, "
              f"{time.time()-t0:.0f}s; fold-ladder cells: "
              f"{dict(sorted(lad.items())) if lad else 'n/a'}", flush=True)
    fn = "census_zoo_depth.json"
    try:
        prev = json.load(open(fn))
    except FileNotFoundError:
        prev = []
    key = lambda r_: (r_["s"], r_["p"], r_["word"], r_["t"])
    seen = {key(r_) for r_ in out}
    json.dump([r_ for r_ in prev if key(r_) not in seen] + out,
              open(fn, "w"))
    print(f"wrote {len(out)} rows")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [8, 12, 16, 20])
