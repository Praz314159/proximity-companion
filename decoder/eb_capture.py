"""E-B — beyond-guarantee capture of the ensemble decoder.

Runs SmoothFoldedGR over the full matching ensemble (8 odd shifts x 2
offsets + the antipodal matching) on the 2423 record word at t = 17,
multiplicities r in {3, 4}, and measures which true list members appear
as roots despite the GR guarantee not covering them (the guarantee
threshold at these parameters exceeds any member's concentration).
Every found candidate is verified by direct agreement (soundness is
free); capture = distinct verified members / 2423.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smooth_folded_gr as sfg

HERE = os.path.dirname(os.path.abspath(__file__))
W = json.load(open(os.path.join(HERE, "../data/record-words-s32/word_L2423_s114.json")))
P, S, K, T = W["p"], 32, 14, 17
w = W["w"]

found = {}
for r in (3, 4):
    for shift in list(range(1, 16, 2)) + [16]:
        offsets = [0] if shift == 16 else [0, 1]
        for off in offsets:
            t0 = time.time()
            out = sfg.decode(w, P, S, K, T, m=2, r=r, shift=shift,
                             offset=off)
            for f, agree, ev in out:
                found[tuple(f)] = max(found.get(tuple(f), 0), agree)
            print(f"r={r} shift={shift} off={off}: {len(out)} members "
                  f"({time.time() - t0:.1f}s, union {len(found)})",
                  flush=True)
print(f"\nE-B: ensemble captured {len(found)} distinct verified members "
      f"of 2423 ({100 * len(found) / 2423:.2f}%)")
