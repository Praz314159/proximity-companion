"""Stage 23 — the n-scaling probes at the doubled scale (materialized from
the 2026-07-21 inline runs; the decisive C-prime measurements).

Both probes decode a composed word through ALL C(32,14) = 471M information
sets — the first exact decodes at this scale on CPU (the post-#8 kernel).

A. (32,14,16) @ KoalaBear: W(x) = w_top,16(x^2), the composed fold-ladder.
   PRE-REGISTERED: L >= 810 all at agreement 16; exactly 810 = polynomial /
   defense-flavored.  RESULT: L = 810 EXACTLY, profile {16: 810} (29 min).
   FT-1 injection onto; FT-2 saturated at equality; the ladder list is
   CONSTANT across the fold.

B. (32,14,18) @ 65537: the composed odd-cell 18-word W18(x^2).
   PRE-REGISTERED: L >= 18 (ladder gives 7); measures whether the mixed
   excess grows with scale.  RESULT: L = 18 EXACTLY, profile {18:16, 20:2}
   — agreements double, nothing new; the 18/7 = 2.6x excess is
   SCALE-INVARIANT under composition.

Remaining enemy: NATIVE dense words at s=32 (non-compositions) — the SH
lemma in experimental form; probing them = warm-started search at scale.
"""
import time
from collections import Counter

import numpy as np
import vanish


def decode_cell(p, W, k, t, label):
    dom32 = list(vanish.subgroup(p, 32))
    t0 = time.time()
    members = vanish.list_decode(p, dom32, k, W, t)
    agree = (members.astype(np.int64)
             == np.array(W, dtype=np.int64)[None, :]).sum(axis=1)
    print(f"{label}: L = {len(members)}  "
          f"profile = {dict(sorted(Counter(agree.tolist()).items()))}  "
          f"({time.time()-t0:.0f}s)")


def main():
    # A: composed fold-ladder at KB
    p = 2130706433
    wtop16 = list(vanish.top_word(p, 16, 8, 4))
    W = [wtop16[i % 16] for i in range(32)]
    decode_cell(p, W, 14, 16, "(32,14,16) @ KB composed fold-ladder")

    # B: composed odd-cell 18-word at 65537
    p = 65537
    dom16 = list(vanish.subgroup(p, 16))
    best = (0, None)
    for seed in range(200):
        c, members, traj = vanish.optimize_pencil(p, dom16, 7, 9, 5, 3000, seed)
        if len(members) > best[0]:
            best = (len(members), list(c))
    print(f"recovered odd-cell word: L = {best[0]}")
    W = [best[1][i % 16] for i in range(32)]
    decode_cell(p, W, 14, 18, "(32,14,18) @ 65537 composed 18-word")


if __name__ == "__main__":
    main()
