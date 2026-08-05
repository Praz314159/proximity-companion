"""The 32-cell resonance-spectrum sweep (the excess-2 sink-variety
census at (32, 15, 17)).

Cells up to dilation are represented by (class = k, pair = {0, 16}),
k = 0..31 (each orbit contains exactly one pair-0 cell; k is the
invariant c + 16a mod 32). For each cell: the full lambda(S)-vote
spectrum over C(30,15) subsets; saved per cell: all votes with
mult >= 100 (packed), the diagonal top-10, and the 2D top-40.

Usage: spectrum_sweep.py --shard {0,1}
Output: /workspace/out/specsweep_k<k>.json + progress log.
"""
import argparse
import json
import math
import sys

import numpy as np

sys.path.insert(0, "/workspace")
import cupy as cp  # noqa: E402
import vanish  # noqa: E402
from cloud_engine import binom_table, unrank_block  # noqa: E402

P, S, K = 2130706433, 32, 15
CHUNK = 1 << 20
A = 0  # pair {0, 16}


def cell_spectrum(cls):
    vs = vanish.VsSpace(P, S, K)
    dom = vs.domain()
    g_cls = dom[cls]
    spikes = [A, A + 16]
    others = [i for i in range(S) if i not in spikes]
    total = math.comb(30, 15)
    T = binom_table(30, 15)
    xo = cp.asarray([dom[i] for i in others], dtype=cp.int64)
    xs_sp = cp.asarray([dom[i] for i in spikes], dtype=cp.int64)
    tvals = cp.asarray([(pow(x, 15, P) + g_cls * pow(x, 31, P)) % P
                        for x in dom], dtype=cp.int64)
    to = tvals[cp.asarray(others)]
    tsp = tvals[cp.asarray(spikes)]

    def powv(base, e):
        r = cp.ones_like(base)
        b = base % P
        while e:
            if e & 1:
                r = r * b % P
            b = b * b % P
            e >>= 1
        return r

    parts = []
    for lo in range(0, total, CHUNK):
        ranks = cp.arange(lo, min(lo + CHUNK, total), dtype=cp.int64)
        idx = unrank_block(ranks, 30, 15, T, cp)
        B = idx.shape[0]
        pts = cp.concatenate([cp.broadcast_to(xs_sp, (B, 2)), xo[idx]],
                             axis=1)
        ys = cp.concatenate([cp.broadcast_to(tsp, (B, 2)), to[idx]],
                            axis=1)
        sig1 = pts.sum(axis=1) % P
        diffs = (pts[:, :, None] - pts[:, None, :]) % P
        D = cp.ones((B, 17), dtype=cp.int64)
        for t in range(17):
            col = diffs[:, :, t].copy()
            col[:, cp.arange(17) == t] = 1
            D = D * col % P
        Dinv = powv(D, P - 2)
        w15 = (sig1[:, None] - pts) % P
        A16 = (ys * Dinv % P).sum(axis=1) % P
        A15 = (P - (ys * w15 % P * Dinv % P).sum(axis=1) % P) % P
        B16a, B16b = Dinv[:, 0], Dinv[:, 1]
        B15a = (P - w15[:, 0] * Dinv[:, 0] % P) % P
        B15b = (P - w15[:, 1] * Dinv[:, 1] % P) % P
        det = (B16a * B15b - B16b * B15a) % P
        ok = det != 0
        dinv = powv(cp.where(ok, det, 1), P - 2)
        la = ((P - A16) * B15b - (P - A15) * B16b) % P * dinv % P
        lb = (B16a * (P - A15) - B15a * (P - A16)) % P * dinv % P
        parts.append((la * P + lb)[ok].astype(cp.uint64))
    keys = cp.sort(cp.concatenate(parts))
    parts = None
    edge = cp.flatnonzero(keys[1:] != keys[:-1]) + 1
    z = cp.zeros(1, dtype=edge.dtype)
    starts = cp.concatenate([z, edge])
    ends = cp.concatenate([edge, cp.asarray([int(keys.size)])])
    lens = (ends - starts).astype(cp.int64)

    def unpack(sel_idx):
        out = []
        for i in cp.asnumpy(sel_idx):
            kk = int(keys[int(starts[int(i)])])
            out.append([kk // P, kk % P, int(lens[int(i)])])
        return out

    heavy_idx = cp.flatnonzero(lens >= 100)
    heavy = unpack(heavy_idx)
    top2d = unpack(cp.argsort(lens)[::-1][:40])
    # diagonal tops
    first = keys[starts.astype(cp.int64)]
    diag_runs = cp.flatnonzero((first // P) == (first % P))
    dlens = lens[diag_runs]
    dorder = diag_runs[cp.argsort(dlens)[::-1][:10]]
    topdiag = unpack(dorder)
    return heavy, top2d, topdiag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True, choices=[0, 1])
    args = ap.parse_args()
    for k in range(args.shard, 32, 2):
        heavy, top2d, topdiag = cell_spectrum(k)
        json.dump({"k": k, "cls": k, "pair": A, "heavy": heavy,
                   "top2d": top2d, "topdiag": topdiag},
                  open(f"/workspace/out/specsweep_k{k}.json", "w"))
        print(f"k={k}: heavy {len(heavy)}, top2d mult {top2d[0][2]}, "
              f"topdiag mult {topdiag[0][2] if topdiag else 0}",
              flush=True)
    print(f"SWEEP-{args.shard}-DONE", flush=True)


if __name__ == "__main__":
    main()
