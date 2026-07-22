#!/usr/bin/env python3
"""
Analyze a completed s=64 bad-set (the norms_ingest binary output).

Runs the verification gates, the census-by-height law, the worst-inflation
tracker, and the s11 sealed-prediction scorecard; writes small JSON slices
for transfer home so the full ~23GB artifact need not move for the science.

Designed to run pod-side (needs ~1.2x the counts-file size in RAM). No
vanish import required -- pure numpy over the .bin files.

Usage:
    python analyze_badset.py --prefix /workspace/badset_s64_w12 --wmax 12
    python analyze_badset.py --prefix .../badset_s64_w10 --wmax 10   # reproduces s08
"""
import argparse
import json
from math import comb

import numpy as np

# s11 sealed predictions: primes committed (with predicted new-orbit counts)
# BEFORE the w=12 dataset existed. This is the mechanism's out-of-sample exam.
S11_PRIMES = [
    29422602241, 10745754433, 45610256129, 4946965889, 6042677633, 7158795521,
    37794423169, 5344767553, 152133825793, 15360742081, 4534645057, 6791248001,
    60587975233, 54148652417, 5925644033, 17740636289, 7007654273, 56698782593,
    5422954561, 8935195649, 16096557121, 5525171713, 46017125633, 4982987777,
    15891136321, 4880206657, 9507891457, 23871225857, 54263005249, 10199822657,
]

ORBIT = 64          # dilation-orbit size at s = 64 (kernel vectors per orbit)
HALF = 32           # s/2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True,
                    help="path prefix of the .{primes,counts,flags}.bin files")
    ap.add_argument("--wmax", type=int, required=True)
    ap.add_argument("--out", default=None,
                    help="directory for slice JSONs (default: prefix's directory)")
    a = ap.parse_args()
    ncol = a.wmax + 1
    out = a.out or a.prefix.rsplit("/", 1)[0]

    primes = np.fromfile(a.prefix + ".primes.bin", dtype="<u8")
    counts = np.fromfile(a.prefix + ".counts.bin", dtype="<u8").reshape(-1, ncol)
    flags = np.fromfile(a.prefix + ".flags.bin", dtype=np.uint8).astype(bool)
    n = len(primes)
    print(f"rows: {n:,}   flagged(unsafe): {int(flags.sum()):,}")
    assert len(counts) == n and len(flags) == n, "row-count mismatch across files"

    # NB: the shard-completeness gate (raw enumeration total = C(32,w)*2^w) is
    # a PARSE-TIME invariant checked against the mass_by_weight the ingest
    # RETURNS -- it is not recoverable from counts.bin, which holds the
    # Galois-normalized per-prime bad-set counts (a different, smaller sum).
    # Confirm completeness from the ingest's own printed return value.
    mass_ok = None  # not checkable here; verified at ingest time

    # gate 2: Parseval, largest bad prime at each weight <= w^16
    nmax = {w: (int(primes[counts[:, w] > 0].max()) if (counts[:, w] > 0).any() else 0)
            for w in range(1, ncol)}
    pars_ok = all(nmax[w] <= w ** 16 for w in range(1, ncol))
    print("GATE Parseval N_max(w) <= w^16:", "PASS" if pars_ok else "FAIL")
    print("largest bad prime by weight:", nmax)

    # census: orbits per prime; inflation = sum_w count_w * quantum_w
    K = (counts.sum(axis=1) // ORBIT).astype(np.int64)
    M0 = comb(HALF, HALF // 2)                       # 601,080,390
    quanta = np.array(
        [comb(HALF - w, (HALF - w) // 2) if (HALF - w) % 2 == 0 else 0
         for w in range(ncol)], dtype=np.float64)
    gains = counts.astype(np.float64) @ quanta
    cross = comb(2 * HALF, HALF) // M0               # 3,048,883,595
    print(f"\ncrossover p* = {cross:,}   (structural zero-bucket M0 = {M0:,})")
    census = []
    for cut, name in [(cross, "above crossover"), (10 ** 12, "above 1e12"),
                      (10 ** 13, "above 1e13"), (10 ** 14, "above 1e14")]:
        m = primes > cut
        nn = int(m.sum())
        if nn < 100:
            continue
        t = K[m]
        hist = np.bincount(np.clip(t, 0, 6)).tolist()
        gi = int(np.argmax(gains[m]))
        ratio = 1 + gains[m][gi] / M0
        multi = int((t > 1).sum())
        print(f"[{name}] n={nn:,}  multi-orbit={multi:,} ({100*multi/nn:.2f}%)"
              f"  hist(0..6)={hist}  WORST={ratio:.4f} at p={int(primes[m][gi]):,}")
        census.append({"cut": int(cut), "name": name, "n": nn, "multi": multi,
                       "hist": hist, "worst_ratio": ratio,
                       "worst_p": int(primes[m][gi])})

    # s11 sealed-prediction scorecard
    s11 = np.array(sorted(S11_PRIMES), dtype=np.uint64)
    idx = np.searchsorted(primes, s11)
    s11_rows = []
    print("\ns11 sealed-prediction slice (measured orbit counts at w=11, w=12):")
    for p0, i in zip(s11.tolist(), idx.tolist()):
        found = i < n and int(primes[i]) == p0
        row = {"p": int(p0), "found": bool(found),
               "counts": counts[i].tolist() if found else None,
               "w11_orbits": int(counts[i][11] // ORBIT) if (found and ncol > 11) else 0,
               "w12_orbits": int(counts[i][12] // ORBIT) if (found and ncol > 12) else 0}
        s11_rows.append(row)
        print(f"  p={p0:>13}  found={found}  "
              f"w11={row['w11_orbits']}  w12={row['w12_orbits']}")

    # top-1000 most-inflated primes for the record + figures
    top = np.argsort(gains)[-1000:][::-1]
    top_rows = {"p": primes[top].tolist(),
                "gain_ratio": (1 + gains[top] / M0).tolist(),
                "counts": counts[top].tolist()}

    json.dump({"n_rows": n, "flagged": int(flags.sum()), "mass_ok": mass_ok,
               "parseval_ok": pars_ok, "nmax_by_weight": nmax,
               "crossover": int(cross), "census": census},
              open(f"{out}/analyze_summary_w{a.wmax}.json", "w"), indent=2)
    json.dump(s11_rows, open(f"{out}/s11_slice_w{a.wmax}.json", "w"))
    json.dump(top_rows, open(f"{out}/top1000_w{a.wmax}.json", "w"))
    print(f"\nslices written to {out}/: "
          f"analyze_summary_w{a.wmax}.json, s11_slice_w{a.wmax}.json, "
          f"top1000_w{a.wmax}.json")


if __name__ == "__main__":
    main()
