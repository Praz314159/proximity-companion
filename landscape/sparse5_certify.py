"""Stage 22 — 5-sparse exhaustive certification at s=16 (materialized from
the 2026-07-21 inline run; results recorded below and pinned in suite/s16).

All C(8,5) = 56 five-coordinate supports, exhaustive over p^3 slope triples
via vanish.cut_max_sparse, at p = 97 (transfer lemma: the mod-97 max
upper-bounds characteristic zero). Any raw-cut exceeder above 810 is
decoded for its true codeword count.

RESULT (2026-07-21, ~19 min): 8 exceeding supports, ALL known monsters —
3074 on supports containing {1,3,5,7} (antipodal-pair bumps, L = 72,
profile {8:71, 14:1}); 1336 (agreement-13 riders, L = 50). Max L over
exceeders = 72 << 810: the <=5-sparse L-certification HOLDS; zero new
families in three consecutive strata.
"""
import time
from collections import Counter
from itertools import combinations

import numpy as np
import vanish

P = 97


def main():
    dom = vanish.subgroup(P, 16)
    t0 = time.time()
    results = []
    for sup in combinations(range(1, 9), 5):
        mx, coeffs = vanish.cut_max_sparse(P, dom, 8, list(sup))
        results.append((int(mx), sup, [int(c) for c in coeffs]))
    results.sort(reverse=True)
    print(f"exhaustive over 56 supports in {time.time()-t0:.0f}s")
    max_l = 0
    for mx, sup, cf in results:
        if mx <= 810:
            continue
        b = [0] * 9
        b[sup[0]] = cf[0]
        for sidx, v in zip(sup[1:], cf[1:]):
            b[sidx] = v
        w = vanish.word_from_syndrome(P, list(dom), 8, [x % P for x in b])
        members = vanish.list_decode(P, list(dom), 7, list(w), 8)
        agree = (members.astype(np.int64)
                 == np.array(w, dtype=np.int64)[None, :]).sum(axis=1)
        prof = dict(sorted(Counter(agree.tolist()).items()))
        max_l = max(max_l, len(members))
        print(f"  supp {sup}: cut {mx} -> L = {len(members)}  {prof}")
    print(f"MAX L over exceeders = {max_l}  "
          f"({'HOLDS' if max_l <= 810 else 'VIOLATION'})")


if __name__ == "__main__":
    main()
