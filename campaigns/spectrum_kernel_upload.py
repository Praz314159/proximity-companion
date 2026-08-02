"""The lambda(S)-spectrum kernel — the complete 1-pair resonance
spectrum of a spike configuration, in one GPU pass.

For the cell (class c, pair a) at (32, 15, 17): every 17-subset
S containing the pair {a, a+16} imposes two linear conditions on the
spike weights (lam_a, lam_b), namely c15(S, w) = c16(S, w) = 0 for
w = x^15 + zeta^c x^31 + lam_a d_a + lam_b d_b. Each nondegenerate S
therefore VOTES for one point lam(S) in F_p^2. The spectrum is the
multiplicity histogram of these C(30,15) = 155,117,520 votes:
resonances are the heavy points, and the multiplicity of a resonance
counts exactly the firing subsets of the resonant word that contain
the pair.

Conditions per S (classical divided-difference forms):
    c16(S, y) =  sum_x y(x) / D_x,      D_x = prod_{z in S, z != x} (x - z)
    c15(S, y) = -sum_x y(x) (sig1 - x) / D_x,   sig1 = sum_{z in S} z
applied to y = top word and y = each spike delta.

Gate: at (c, a) = (16, 13) the top spectrum point must be the known
resonance (lam*, lam*) with lam* = 289170515 (the L = 2472 record
cell). Output: top-30 spectrum with multiplicities.
"""
import argparse
import json
import math
import sys

import numpy as np

sys.path.insert(0, "/workspace")
import cupy as cp  # noqa: E402
from cloud_engine import binom_table, unrank_block  # noqa: E402
import vanish  # noqa: E402

P, S, K = 2130706433, 32, 15
CHUNK = 1 << 20


def spectrum(cls, a, verbose=True):
    vs = vanish.VsSpace(P, S, K)
    dom = vs.domain()
    g_cls = dom[cls]
    spikes = [a, a + 16]
    others = [i for i in range(S) if i not in spikes]
    n0, r0 = 30, 15
    total = math.comb(n0, r0)
    T = binom_table(n0, r0)
    xo = cp.asarray([dom[i] for i in others], dtype=cp.int64)
    xs_sp = cp.asarray([dom[i] for i in spikes], dtype=cp.int64)
    tvals = cp.asarray(
        [(pow(x, 15, P) + g_cls * pow(x, 31, P)) % P for x in dom],
        dtype=cp.int64)
    to = tvals[cp.asarray(others)]
    tsp = tvals[cp.asarray(spikes)]

    def powmod_vec(base, e):
        result = cp.ones_like(base)
        b = base % P
        while e:
            if e & 1:
                result = result * b % P
            b = b * b % P
            e >>= 1
        return result

    keys_parts = []
    degen = 0
    for lo in range(0, total, CHUNK):
        ranks = cp.arange(lo, min(lo + CHUNK, total), dtype=cp.int64)
        idx = unrank_block(ranks, n0, r0, T, cp)      # (B, 15) into others
        B = idx.shape[0]
        pts = cp.concatenate(
            [cp.broadcast_to(xs_sp, (B, 2)), xo[idx]], axis=1)  # (B, 17)
        ys = cp.concatenate(
            [cp.broadcast_to(tsp, (B, 2)), to[idx]], axis=1)    # top values
        sig1 = pts.sum(axis=1) % P
        # D_x = prod over z != x of (x - z)
        diffs = (pts[:, :, None] - pts[:, None, :]) % P          # (B,17,17)
        D = cp.ones((B, 17), dtype=cp.int64)
        for t in range(17):
            col = diffs[:, :, t].copy()
            eye = cp.arange(17)
            col[:, eye == t] = 1
            D = D * col % P
        Dinv = powmod_vec(D, P - 2)
        w15 = (sig1[:, None] - pts) % P
        A16 = (ys * Dinv % P).sum(axis=1) % P
        A15 = (P - (ys * w15 % P * Dinv % P).sum(axis=1) % P) % P
        # spike deltas occupy S-slots 0 and 1
        B16a, B16b = Dinv[:, 0], Dinv[:, 1]
        B15a = (P - w15[:, 0] * Dinv[:, 0] % P) % P
        B15b = (P - w15[:, 1] * Dinv[:, 1] % P) % P
        det = (B16a * B15b - B16b * B15a) % P
        ok = det != 0
        degen += int((~ok).sum())
        dinv = powmod_vec(cp.where(ok, det, 1), P - 2)
        rhs16 = (P - A16) % P
        rhs15 = (P - A15) % P
        la = (rhs16 * B15b - rhs15 * B16b) % P * dinv % P
        lb = (B16a * rhs15 - B15a * rhs16) % P * dinv % P
        keys = (la * P + lb)[ok]
        keys_parts.append(keys.astype(cp.uint64))
        if verbose and lo % (CHUNK * 32) == 0:
            print(f"  {lo}/{total}", flush=True)
    keys = cp.concatenate(keys_parts)
    keys_parts = None
    keys = cp.sort(keys)
    edge = cp.flatnonzero(keys[1:] != keys[:-1]) + 1
    z = cp.zeros(1, dtype=edge.dtype)
    starts = cp.concatenate([z, edge])
    ends = cp.concatenate([edge, cp.asarray([keys.size])])
    lens = (ends - starts).astype(cp.int64)
    order = cp.argsort(lens)[::-1][:30]
    out = []
    for i in cp.asnumpy(order):
        kk = int(keys[int(starts[int(i)])])
        out.append((kk // P, kk % P, int(lens[int(i)])))
    return out, degen, int(keys.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", type=int, default=16)
    ap.add_argument("--pair", type=int, default=13)
    args = ap.parse_args()
    top, degen, votes = spectrum(args.cls, args.pair)
    print(f"\nspectrum of (c={args.cls}, a={args.pair}): {votes} votes, "
          f"{degen} degenerate", flush=True)
    for la, lb, mult in top[:20]:
        tag = ""
        if la == lb:
            tag = f"  EQUAL-WEIGHT (lam = {la})"
        print(f"  mult {mult:>7}  lam = ({la}, {lb}){tag}", flush=True)
    json.dump({"cls": args.cls, "pair": args.pair,
               "top": [[int(x) for x in t] for t in top]},
              open(f"/workspace/out/spectrum_c{args.cls}_a{args.pair}.json",
                   "w"))
    print("SPECTRUM-DONE", flush=True)


if __name__ == "__main__":
    main()
