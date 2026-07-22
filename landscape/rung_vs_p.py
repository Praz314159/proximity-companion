"""Rung ratios vs p at s=16 — the prime axis run from inside the descent proof.

For each prime p = 1 (mod 16): measure by convergent greedy
    K(16,7,8)   and   K(15,6,7)     (10 pencil seeds each)
and report the rung ratio K16/K15 against the unconditional bound n/t = 2,
plus the self-similarity of the extremizer (through-point counts per
coordinate vs K15) and its bucket-ness (maxfr).

Prime set: the COMPLETE s=16 accident set {97, 113, 193, 353, 577} (largest
possible — anticorrelation confines mu16 accidents to tiny primes; verified
by full sweep to 20000) + volume-matched clean primes {241, 257, 337, 433,
593} + mid/large clean {3617, 65537}. Matched pairs isolating the accident
variable at ~equal volume: (577, 593), (353, 337), (193, 241).

Questions:
  Q1  Is rung tightness (ratio ~ 2.0, self-similar extremizers) p-uniform?
  Q2  Do accident primes push K above volume-matched clean primes
      (accidents reach the max) or not (accidents confined to buckets)?
  Q3  Are extremizers at accident primes bucket-like (maxfr up) or still
      entropy-typical?

Output: rung_vs_p.json
"""
import json

import numpy as np
import vanish
import trajectories as T

PRIMES = [97, 113, 193, 241, 257, 337, 353, 433, 577, 593, 3617, 65537]
NSEED = 10


def best_greedy(p, dom, k, t, nseed):
    best = None
    petals = max(1, (len(dom) - k + 1) // (t - k + 1))
    for sd in range(nseed):
        sw = T.pencil_seed(p, dom, k, petals, np.random.default_rng(sd))
        w, steps = T.greedy_traj(p, dom, k, t, sw)
        if best is None or steps[-1]["L"] > best[1]["L"]:
            best = (w, steps[-1])
    return best  # (word, final step stats)


def through_counts(p, dom, k, t, w):
    members = vanish.list_decode(p, dom, k, w, t)
    P = np.array(members, dtype=np.int64).reshape(len(members), len(dom))
    wv = np.array(w, dtype=np.int64)
    return (P == wv[None, :]).sum(axis=0)   # through(x) per coordinate


if __name__ == "__main__":
    rows = []
    for p in PRIMES:
        dom = list(vanish.subgroup(p, 16))
        mx_bucket = vanish.dist_stats_q1(p, 16, 8)[0]
        w16, f16 = best_greedy(p, dom, 7, 8, NSEED)
        w15, f15 = best_greedy(p, dom[1:], 6, 7, NSEED)
        K16, K15 = f16["L"], f15["L"]
        th = through_counts(p, dom, 7, 8, w16)
        row = dict(p=p, bucket=int(mx_bucket), mean_t8=round(12870 / p, 1),
                   K16=K16, K15=K15,
                   ratio=round(K16 / K15, 4),
                   maxfr16=f16["maxfr"],
                   th_min=int(th.min()), th_max=int(th.max()),
                   simult=round(float(th.min()) / K15, 3),
                   rung_ok=bool(K16 <= 2 * K15))
        rows.append(row)
        print(f"p={p:>6} bucket={row['bucket']:>4} mean={row['mean_t8']:>6} | "
              f"K16={K16:>5} K15={K15:>5} ratio={row['ratio']:<6} "
              f"maxfr={row['maxfr16']:<7} through[min,max]=[{row['th_min']},"
              f"{row['th_max']}] simult={row['simult']} "
              f"{'OK' if row['rung_ok'] else 'UNDER-CONV(15-cell)'}", flush=True)
    with open("rung_vs_p.json", "w") as f:
        json.dump(rows, f)
    print("wrote rung_vs_p.json")
