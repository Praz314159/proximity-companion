"""Extract the terminal-accident subsets at s = 32.

Every terminal accident (deep hunts v1/v2, vs exact floors) has residue
zero: the accident orbits are subsets S with E_j(S) != 0 exactly but
pi_P(E_j(S)) = 0. This script streams the cloud once per (p, j) target
and records the ranks of ALL subsets with column j = 0 mod p (floor
class + accident orbits together; the exact lift separates them
downstream: intrinsic zeros have E_j(S) = 0 in Z[zeta_32], accident
members have E_j(S) != 0 with p | Norm(E_j(S))).

Output: /workspace/out/accident_ranks.jsonl, one line per (p, j).
"""
import json
import sys

import numpy as np

sys.path.insert(0, "/workspace")
import cupy as cp  # noqa: E402
from cloud_engine import CloudEngine  # noqa: E402

TARGETS = [
    (23726753, [2, 3, 4, 5, 7, 9, 12]),
    (33554593, [2, 3, 6]),
    (47453473, [2, 6]),
    (67108961, [3, 4, 7, 9, 12]),
    (94906849, [2]),
    (134218081, [3]),
    (189812897, [6]),
]

out = open("/workspace/out/accident_ranks.jsonl", "w")
for p, js in TARGETS:
    eng = CloudEngine(p, 32, 15, chunk=1 << 21, light=True)
    eng.verify_pins(n=8)
    collected = {j: [] for j in js}
    for lo in range(0, eng.total, eng.chunk):
        ranks = np.arange(lo, min(lo + eng.chunk, eng.total),
                          dtype=np.int64)
        rows, _ = eng._device_rows(ranks)
        for j in js:
            hit = cp.asnumpy(cp.flatnonzero(rows[:, j] == 0))
            if hit.size:
                collected[j].extend((lo + hit).tolist())
    for j in js:
        out.write(json.dumps({"p": p, "j": j, "ranks": collected[j]}) + "\n")
        out.flush()
        print(f"p={p} j={j}: {len(collected[j])} zero-class subsets",
              flush=True)
print("EXTRACT-DONE", flush=True)
out.close()
