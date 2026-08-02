"""Stage 25 — the zoo across scales: coordinate-family census for even s.

Purpose (2026-07-22, data-first program): collect the s-axis and prime-axis
data needed to GUESS formulas/mechanisms for the coordinate families, not
to certify instances. For each even s (r = s/2, k = r-1), each prime
p = 1 mod s in a small band plus two large primes:

  - per coordinate j = 1..r: zero-fiber size |{S : e_j(comp S) = 0}|,
    max fiber size and whether the argmax value is 0,
  - the top-class value (max fiber of e_r),
  - decoded L of the coordinate word x^{k+j} (selected primes),
  - first-hypothesis check: zero-fiber(e_1) = C(s/2, r/2) (antipodal count)
    at clean primes.

Output: census_zoo_scaling.json (rows keyed by s, p, j).
"""
import json
import sys
import time
from collections import Counter
from math import comb

import numpy as np
import vanish


def is_prime(n):
    if n < 2:
        return False
    for d in range(2, int(n ** 0.5) + 1):
        if n % d == 0:
            return False
    return True


def primes_for(s, band=1500, n_large=12, large_from=30000):
    small = [p for p in range(s + 1, band, s) if is_prime(p)]
    large, p = [], large_from + 1
    p += (-(p - 1)) % s
    while len(large) < n_large:
        if is_prime(p):
            large.append(p)
        p += s
    return small, large


def census(s, p, decode):
    r, k = s // 2, s // 2 - 1
    dom = vanish.subgroup(p, s)
    V = vanish.moment_cloud(p, dom, r)
    rows = []
    top_class = max(Counter(V[:, r].tolist()).values())
    for j in range(1, r + 1):
        cnt = Counter(V[:, j].tolist())
        zero = cnt.get(0, 0)
        vmax, nmax = max(cnt.items(), key=lambda kv: kv[1])
        L = None
        if decode and j < r:
            w = [pow(int(x), k + j, p) for x in dom]
            L = len(vanish.list_decode(p, list(dom), k, w, r))
        rows.append({"s": s, "p": p, "j": j, "zero_fiber": int(zero),
                     "max_fiber": int(nmax), "argmax_zero": bool(vmax == 0),
                     "L_monomial": L, "top_class": int(top_class)})
    return rows


def main(s_list, band=1500):
    out = []
    for s in s_list:
        small, large = primes_for(s, band=band)
        primes = small + [p for p in large if p not in small]
        decode_at = {small[0], *large} if small else set(large)
        t0 = time.time()
        for p in primes:
            out.extend(census(s, p, decode=(p in decode_at)))
        r = s // 2
        anti = comb(s // 2, r // 2) if r % 2 == 0 else None
        e1_large = [row["zero_fiber"] for row in out
                    if row["s"] == s and row["j"] == 1 and row["p"] in large]
        print(f"s={s}: {len(primes)} primes in {time.time()-t0:.0f}s; "
              f"top class {out[-1]['top_class']}; "
              f"e1 zero-fiber at large p: {sorted(set(e1_large))} "
              f"(antipodal C({s//2},{r//2}) = {anti})", flush=True)
    fn = "census_zoo_scaling.json"
    try:
        prev = json.load(open(fn))
    except FileNotFoundError:
        prev = []
    seen = {(r_["s"], r_["p"], r_["j"]) for r_ in out}
    prev = [r_ for r_ in prev if (r_["s"], r_["p"], r_["j"]) not in seen]
    json.dump(prev + out, open(fn, "w"))
    print(f"wrote {len(out)} rows to {fn}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    band = next((int(a.split("=")[1]) for a in argv if a.startswith("--band=")),
                1500)
    s_args = [int(a) for a in argv if not a.startswith("--")]
    main(s_args or [8, 10, 12, 14, 16, 18, 20], band=band)
