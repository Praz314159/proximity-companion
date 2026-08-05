"""Targeted construction probe (pod, follow-up to arm B's S2 novel
word): the inverse-point weight law.

Arm B's best outside-the-family word at (32, 15, 17) is
top(0) - 8 (x^-1 d_x + y^-1 d_y) at the non-antipodal pair
(1, zeta^-2), L = 1711. This probe sweeps that construction shape
exhaustively: every non-antipodal pair, magnitudes m = 1..16, both
signs, base classes c in {0, 1}, through the cut -> mult -> exact
ladder. Question: is (1, zeta^-2) special, or does the law generate a
family — and how does L vary over (pair, m, sign)?
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/workspace")
import vanish  # noqa: E402
from cloud_engine import CloudEngine  # noqa: E402
from decode_gpu import gpu_pool_counts, gpu_list_size  # noqa: E402

P, S, K, R, T = 2_130_706_433, 32, 15, 16, 17
SHOWER, MULT_FLOOR, TIER = 17, 136, 2674

dom = list(vanish.subgroup(P, S))
eng = CloudEngine(P, S, K, light=True)
eng.verify_pins(n=8)
space = eng.space
inv = {i: pow(dom[i], P - 2, P) for i in range(S)}
tops = {c: list(map(int, vanish.top_word(P, S, R, c))) for c in (0, 1)}

# dilation acts transitively on the pair's base point, so i = 0 loses
# nothing; the full grid's cut screen is memory-bound (~hours), the
# quotient's is minutes
cands, metas = [], []
for c in (0, 1):
    for j in range(1, S):
        if j == 16:
            continue
        for m in range(1, 17):
            for sgn in (1, P - 1):
                w = tops[c][:]
                w[0] = (w[0] + sgn * m * inv[0]) % P
                w[j] = (w[j] + sgn * m * inv[j]) % P
                cands.append(w)
                metas.append((c, 0, j, m, "+" if sgn == 1 else "-"))
print(f"{len(cands)} candidates", flush=True)

bs = np.array([space.syndrome(w) for w in cands], dtype=np.int64)
t0 = time.time()
cuts = eng.pool_cut_counts(bs)
print(f"cut screen done ({time.time() - t0:.0f}s), max {cuts.max()}",
      flush=True)

order = np.argsort(cuts)[::-1]
order = [i for i in order if cuts[i] >= SHOWER][:384]
words = [cands[i] for i in order]
t0 = time.time()
mults = gpu_pool_counts(P, dom, words, K, T)
print(f"mult rung on {len(words)} ({time.time() - t0:.0f}s)", flush=True)

rows = []
for i, w, m in zip(order, words, mults):
    if m == 0:
        continue
    l, ov = gpu_list_size(P, dom, w, K, T)
    assert not ov
    rows.append({"meta": metas[i], "cut": int(cuts[i]),
                 "mult": int(m), "L": int(l)})
rows.sort(key=lambda r: -r["L"])
for r in rows[:25]:
    print(r, flush=True)
json.dump({"probe": "inverse-point-law", "cell": [P, S, K, T],
           "n_candidates": len(cands), "screened": len(words),
           "results": rows},
          open("/workspace/invlaw_probe.json", "w"), indent=1)
print("written /workspace/invlaw_probe.json")
