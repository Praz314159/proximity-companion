"""Probe: budget-layer growth across levels (exponent campaign,
step 3).

The growth law's first two factors: the window count (skeletons with
|D'| = L/2) and the budget-passing fraction. Both are exact DPs at
any level; counts overflow u64 above L = 64, so the DP runs in
float64 (positive adds only -- relative error ~1e-15, growth-exact).
Gates: the u64-exact values at L = 32 (3,492,117 / 356,588) and
L = 64 (106,495,542,464,222 / 3,049,510,275,016).

Output: per level L = 16..256, log2 of window, budget pairs, budget
skeletons, and the layer fractions -- the data the assembled
exponent consumes.
"""
import math
import sys

import numpy as np

GATES = {32: (3_492_117, 356_588),
         64: (106_495_542_464_222, 3_049_510_275_016)}


def totals(L):
    half, lg = L // 2, int(math.log2(L))
    vmax = sum(2 * math.gcd(e, L) for e in range(1, half))
    f = np.zeros((L, 2, vmax + 1, half + 1), dtype=np.float64)
    f[0, 0, 0, 0] = 1.0
    for e in range(1, half):
        v = math.gcd(e, L)
        g = f.copy()
        r = np.roll(f, 2 * e, axis=0)[:, ::-1]
        g[:, :, 2 * v:, 2:] += r[:, :, :vmax + 1 - 2 * v, :half - 1]
        r = np.roll(f, e, axis=0)
        g[:, :, v:, 1:] += r[:, :, :vmax + 1 - v, :half]
        f = g
    window = sum(float(f[:, :, :, half - sp].sum()) for sp in (0, 1))
    pairs = 0.0
    skels = 0.0
    for sp in (0, 1):
        used = half - sp
        for pi in (0, 1):
            for T in range(L):
                for pbar in (0, 1):
                    eps_neg = (pbar + sp + pi) % 2 == 1
                    t2 = T if eps_neg else (T + half) % L
                    if t2 % L == 0:
                        continue
                    vs = half * (lg - 2) + math.gcd(t2, L) - half * sp
                    if not 0 <= vs <= vmax:
                        continue
                    w = float(f[T, pbar, vs, used])
                    pairs += w
                    # skeleton counted once: at pi=0, or pi=1 when the
                    # pi=0 partner misses (t2==0 or different valuation)
                    if pi == 0:
                        skels += w
                    else:
                        t2b = T if (pbar + sp) % 2 == 1 else (T + half) % L
                        if t2b % L == 0 or math.gcd(t2b, L) != math.gcd(t2, L):
                            skels += w
    return window, pairs, skels


def main():
    print(f"{'L':>4} {'log2 win':>9} {'log2 pairs':>10} "
          f"{'log2 skel':>10} {'budget frac':>11}")
    for L in (16, 32, 64, 128, 256):
        w, p, s = totals(L)
        if L in GATES:
            gw, gp = GATES[L]
            assert abs(w - gw) / gw < 1e-12, (L, w, gw)
            assert abs(p - gp) / gp < 1e-12, (L, p, gp)
        print(f"{L:>4} {math.log2(w):>9.3f} {math.log2(p):>10.3f} "
              f"{math.log2(s):>10.3f} {s / w:>11.3e}", flush=True)


if __name__ == "__main__":
    main()
