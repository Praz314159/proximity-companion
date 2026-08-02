"""Pointwise L^2 census at s = 32 — the middle-regime probe at scale.

Cell (32, 15): r = s-k-1 = 16, C(32,16) = 601,080,390 subsets,
coordinates e_1..e_16 of complements. For each census prime
p = 1 (mod 32): verify the certificate, stream the cloud once, and
record every coordinate's exact value histogram via the incremental
bincount path (A_j(p) = max multiplicity, distinct count, top-3 bins).

No exact Z[zeta_32] preamble at this scale — the intrinsic floors
M_inf_j and value counts N_j are read off the census itself as the
large-p plateau (where the s=16 ground truth says reductions are
collision-free, distinct_p = N_j and A_j(p) = M_inf_j exactly).

Prime schedule: ALL p = 1 (mod 32) up to 20,000 (the accident zone —
the s=32 two-orbit bad set reached 51,361, so dense coverage matters
there), then ~60 log-spaced primes up to 2^24 (the bincount-path
ceiling). Shards interleave the schedule.

Usage: census_l2_s32.py --shard {0,1}
Output: /workspace/out/l2census_s32_shard{i}.jsonl
"""
import argparse
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/workspace")
from cloud_engine import CloudEngine  # noqa: E402


def primes_1mod32(lo, hi):
    sieve = np.ones(hi + 1, dtype=bool)
    sieve[:2] = False
    for q in range(2, int(hi ** 0.5) + 1):
        if sieve[q]:
            sieve[q * q:: q] = False
    ps = np.flatnonzero(sieve)
    ps = ps[(ps % 32 == 1) & (ps >= lo)]
    return ps.tolist()


def schedule():
    dense = primes_1mod32(97, 20_000)
    sparse_pool = primes_1mod32(20_001, 1 << 24)
    # ~60 log-spaced picks from the sparse pool
    idx = np.unique(np.logspace(0, np.log10(len(sparse_pool) - 1),
                                60).astype(int))
    sparse = [sparse_pool[i] for i in idx]
    return dense + sparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True, choices=[0, 1])
    args = ap.parse_args()

    ps = schedule()
    mine = ps[args.shard:: 2]
    print(f"shard {args.shard}: {len(mine)} primes "
          f"({mine[0]}..{mine[-1]})", flush=True)

    out = open(f"/workspace/out/l2census_s32_shard{args.shard}.jsonl", "w")
    for i, p in enumerate(mine):
        t0 = time.time()
        eng = CloudEngine(p, 32, 15, chunk=1 << 21, light=True)
        eng.verify_pins(n=8)
        vh = eng.value_histograms(top=3)
        rec = {"p": p,
               "h": {j: [vh[j]["distinct"], vh[j]["max_mult"],
                         vh[j]["top"]] for j in vh}}
        out.write(json.dumps(rec) + "\n")
        out.flush()
        amax = max(vh[j]["max_mult"] for j in vh)
        print(f"[{i + 1}/{len(mine)}] p={p} max A_j = {amax} "
              f"({time.time() - t0:.0f}s)", flush=True)
    out.close()
    print(f"L2CENSUS32-{args.shard}-DONE", flush=True)


if __name__ == "__main__":
    main()
