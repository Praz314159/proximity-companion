"""Exhaustive pointwise L^2 census at s = 16 (conj:equidist ground truth).

For EVERY prime p = 1 (mod 16) up to PMAX: build the certified cloud at
(p, 16, 7) (the L^2 cell: r = s-k-1 = 8, C(16,8) = 12870 subsets, coordinates
e_1..e_8 of complements), verify the certificate, and record the exact
value histogram of every coordinate: A_j(p) = max multiplicity,
distinct count, top-3 bins with values. This is the complete pointwise
test of Conjecture 7.1 at s = 16: the conjecture says A_j(p) <=
K_s (1 + N_j / p), so the census yields the true K_16 and the full
worst-prime inventory.

Preamble (shard 0): exact Z[zeta_16] computation of the coordinate
values — N_j (distinct exact values) and M_inf_j (intrinsic max
multiplicity, the p-independent floor of A_j(p)) — via arithmetic in
Z[x]/(x^8 + 1), where multiplication by a domain root is a signed
coefficient rotation.

Usage: census_l2_s16.py --shard {0,1} [--pmax 1000000]
Output: /workspace/out/l2census_s16_shard{i}.jsonl (one line per prime)
"""
import argparse
import itertools
import json
import sys

import numpy as np

sys.path.insert(0, "/workspace")
from cloud_engine import CloudEngine  # noqa: E402


def primes_1mod16(pmax):
    sieve = np.ones(pmax + 1, dtype=bool)
    sieve[:2] = False
    for q in range(2, int(pmax ** 0.5) + 1):
        if sieve[q]:
            sieve[q * q:: q] = False
    ps = np.flatnonzero(sieve)
    return ps[ps % 16 == 1].tolist()


def zeta_mult(vec, i):
    """vec * zeta^i in Z[x]/(x^8+1): signed rotation by i."""
    i %= 16
    sign = 1
    if i >= 8:
        i -= 8
        sign = -1
    out = [0] * 8
    for c, v in enumerate(vec):
        if v == 0:
            continue
        d = c + i
        if d < 8:
            out[d] += sign * v
        else:
            out[d - 8] -= sign * v
    return out


def exact_preamble():
    """N_j and M_inf_j for j = 1..8 over Z[zeta_16], exact."""
    counts = [dict() for _ in range(9)]
    one = [1, 0, 0, 0, 0, 0, 0, 0]
    for sub in itertools.combinations(range(16), 8):
        e = [one] + [[0] * 8 for _ in range(8)]
        for i in sub:
            for c in range(8, 0, -1):
                if any(e[c - 1]):
                    rot = zeta_mult(e[c - 1], i)
                    e[c] = [a + b for a, b in zip(e[c], rot)]
        for j in range(1, 9):
            key = tuple(e[j])
            counts[j][key] = counts[j].get(key, 0) + 1
    return {j: {"N": len(counts[j]),
                "M_inf": max(counts[j].values())} for j in range(1, 9)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True, choices=[0, 1])
    ap.add_argument("--pmax", type=int, default=1_000_000)
    args = ap.parse_args()

    if args.shard == 0:
        pre = exact_preamble()
        json.dump(pre, open("/workspace/out/l2census_s16_exact.json", "w"))
        print(f"exact preamble: {pre}", flush=True)

    ps = primes_1mod16(args.pmax)
    mine = ps[args.shard:: 2]
    print(f"shard {args.shard}: {len(mine)} primes up to {args.pmax}",
          flush=True)

    out = open(f"/workspace/out/l2census_s16_shard{args.shard}.jsonl", "w")
    for i, p in enumerate(mine):
        eng = CloudEngine(p, 16, 7, chunk=1 << 20)  # r = 8: the L^2 cell
        eng.verify_certificate()
        vh = eng.value_histograms(top=3)
        rec = {"p": p,
               "h": {j: [vh[j]["distinct"], vh[j]["max_mult"],
                         vh[j]["top"]] for j in vh}}
        out.write(json.dumps(rec) + "\n")
        if i % 200 == 0:
            out.flush()
            amax = max(vh[j]["max_mult"] for j in vh)
            print(f"[{i}/{len(mine)}] p={p} max A_j = {amax}", flush=True)
    out.close()
    print(f"L2CENSUS-{args.shard}-DONE", flush=True)


if __name__ == "__main__":
    main()
