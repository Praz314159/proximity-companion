"""Exploration C: the delta-deficit anatomy — slot dependence at
64/128 and the level-256 point."""
import sys
sys.path.insert(0, '.')
from probe_layer_laws64 import *  # noqa
from probe_cascade_verify import *  # noqa
import math
import numpy as np

def forced_dp(L, slot, forced):
    half, lg = L // 2, int(math.log2(L))
    vmax = sum(2 * math.gcd(e, L) for e in range(1, half))
    f = np.zeros((L, 2, vmax + 1, half + 1), dtype=np.float64)
    f[0, 0, 0, 0] = 1.0
    for e in range(1, half):
        v = math.gcd(e, L)
        if e == slot and forced is not None:
            if forced == 0:
                continue
            g = np.zeros_like(f)
            if forced == 1:
                r = np.roll(f, 2 * e, axis=0)[:, ::-1]
                g[:, :, 2 * v:, 2:] += r[:, :, :vmax + 1 - 2 * v, :half - 1]
            else:
                r = np.roll(f, e, axis=0)
                g[:, :, v:, 1:] += r[:, :, :vmax + 1 - v, :half]
            f = g
            continue
        g = f.copy()
        r = np.roll(f, 2 * e, axis=0)[:, ::-1]
        g[:, :, 2 * v:, 2:] += r[:, :, :vmax + 1 - 2 * v, :half - 1]
        r = np.roll(f, e, axis=0)
        g[:, :, v:, 1:] += r[:, :, :vmax + 1 - v, :half]
        f = g
    s = 0.0
    for sp in (0, 1):
        for pi in (0, 1):
            for T in range(L):
                for pbar in (0, 1):
                    eps_neg = (pbar + sp + pi) % 2 == 1
                    t2 = T if eps_neg else (T + half) % L
                    if t2 % L == 0:
                        continue
                    vs = half * (lg - 2) + math.gcd(t2, L) - half * sp
                    if 0 <= vs <= vmax:
                        s += float(f[T, pbar, vs, half - sp])
    return s

for L, slots in ((64, (3, 9, 15, 25)), (128, (3, 15, 31, 51)),
                 (256, (3, 63))):
    tot = forced_dp(L, None, None)
    for j in slots:
        ph = forced_dp(L, j, 2) / tot
        print(f"L={L} slot {j}: P[half] = {ph:.6f}  "
              f"delta = {1 - 2 * ph:+.6f}  "
              f"deficit(1/3 - delta) = {1/3 - (1 - 2 * ph):+.2e}",
              flush=True)
