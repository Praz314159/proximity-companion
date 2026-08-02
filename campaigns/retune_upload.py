"""Retune sweep — per-cell equal-weight summit hunt on the record line.

The family map found the equal-weight resonance transplants along the
line c - 2a = 6/22 (mod 32) with cell-dependent elevation 2402..2472
(record 2472 at (16, 13), fixed lambda*). This sweep scans lambda
per cell to find each cell's true summit: is the elevation intrinsic
to the cell, or was the fixed lambda* slightly off-resonance?

Candidates per cell: lambda* mu_32 multiples, dyadic ladder probes,
4 * mu_32 (the (30,7) resonance was lambda = 4), small integers,
6 random zero-background controls.

  --line {6,22}: which offset line (one per GPU).
"""
import argparse
import json
import random
import sys

sys.path.insert(0, "/workspace")
from decode_gpu import gpu_list_size  # noqa: E402

import vanish  # noqa: E402

P = 2130706433
S, K, T = 32, 15, 17
LAM = 289170515  # mu0-normalized equal weight of the 2423 word

vs32 = vanish.VsSpace(P, S, K)
DOM = vs32.domain()


def eq_word(cls, a, lam):
    w = [(pow(x, 15, P) + DOM[cls] * pow(x, 31, P)) % P for x in DOM]
    w[a] = (w[a] + lam) % P
    w[a + 16] = (w[a + 16] + lam) % P
    return w


def decode(w):
    L = gpu_list_size(P, DOM, w, K, T)
    return int(L[0] if isinstance(L, tuple) else L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", type=int, required=True, choices=[6, 22])
    args = ap.parse_args()

    # gates: the two known equal-weight resonances
    assert decode(eq_word(2, 14, LAM)) == 2423
    assert decode(eq_word(30, 7, 4)) == 2423
    print("GATES PASS", flush=True)

    inv2 = pow(2, P - 2, P)
    rng = random.Random(31)
    cands = ([LAM * DOM[j] % P for j in range(16)]
             + [LAM * 2 % P, LAM * inv2 % P]
             + [4 * DOM[j] % P for j in range(16)]
             + list(range(1, 9))
             + [rng.randrange(1, P) for _ in range(6)])

    results = {}
    for a in range(16):
        cls = (2 * a + args.line) % 32
        best = (0, None)
        for lam in cands:
            L = decode(eq_word(cls, a, lam))
            results[f"c{cls}|a{a}|{lam}"] = L
            if L > best[0]:
                best = (L, lam)
        print(f"cell (c={cls}, a={a}): max L = {best[0]} at lam={best[1]}",
              flush=True)

    json.dump({"p": P, "line": args.line, "results": results},
              open(f"/workspace/out/retune_line{args.line}.json", "w"))
    print(f"RETUNE-{args.line}-DONE", flush=True)


if __name__ == "__main__":
    main()
