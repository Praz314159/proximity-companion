"""Probe: the family sum F exactly, in one DP (exponent campaign,
step 5).

Summing all 2^m subset-parity characters of the fold-orbit family
collapses: sum_T S(chi_T) = 2^m * #{budget pairs whose orbit
parities all match t2} (product formula: prod_o (1 + eps_o)).
The matching count is one DP: slots reordered into orbit pairs
(j, L/2 - j); a parity bit lives only while inside a pair, then
folds into a tracker = which single orbit (if any) has odd slot
parity; two odd orbits are dead (t2 flips exactly one). At the
leaf, t2's own orbit must be the odd one (or none, when t2 is even
or in the excluded {1, L/2-1} orbit).

Gates: at L = 64 the F-sum must reproduce the subset-enumerated
1.9897; the tracker DP's accepted count is exact.
Output: exact F(64), F(128); F-part of corr at both levels.
"""
import math
import sys

import numpy as np

sys.path.insert(0, '.')

PAIRS_EXACT = {64: 3_049_510_275_016.0}


def orbit_list(L):
    return [j for j in range(3, L // 4, 2)]


def totals_pairs(L):
    """Plain budget-pair total (float DP), for the denominator."""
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


def f_exact(L):
    half, lg = L // 2, int(math.log2(L))
    vmax = sum(2 * math.gcd(e, L) for e in range(1, half))
    obs = orbit_list(L)
    m = len(obs)
    ntr = m + 1                    # tracker: 0 = none, i+1 = orbit i
    # slot order: orbit pairs first, then the rest
    order = []
    for j in obs:
        order.append((j, True))
        order.append((half - j, True))
    rest = [e for e in range(1, half)
            if e not in {x for j in obs for x in (j, half - j)}]
    order += [(e, False) for e in rest]
    # state: (T, pbar, vs, used, bit, tracker)
    f = np.zeros((L, 2, vmax + 1, half + 1, 2, ntr), dtype=np.float64)
    f[0, 0, 0, 0, 0, 0] = 1.0
    for idx, (e, in_orbit) in enumerate(order):
        v = math.gcd(e, L)
        g = f.copy()
        r = np.roll(f, 2 * e, axis=0)[:, ::-1]
        g[:, :, 2 * v:, 2:, :, :] += r[:, :, :vmax + 1 - 2 * v,
                                       :half - 1, :, :]
        r = np.roll(f, e, axis=0)
        if in_orbit:
            # H-choice flips the bit
            g[:, :, v:, 1:, 0, :] += r[:, :, :vmax + 1 - v, :half, 1, :]
            g[:, :, v:, 1:, 1, :] += r[:, :, :vmax + 1 - v, :half, 0, :]
        else:
            g[:, :, v:, 1:, :, :] += r[:, :, :vmax + 1 - v, :half, :, :]
        f = g
        # orbit boundary: fold the bit into the tracker
        if in_orbit and idx % 2 == 1:
            oi = idx // 2          # orbit index just completed
            # bit=1 & tracker none -> tracker oi+1; bit=1 & tracked -> dead
            f[:, :, :, :, 0, oi + 1] += f[:, :, :, :, 1, 0]
            f[:, :, :, :, 1, :] = 0.0
    # leaf: acceptance per (sp, pi, T, pbar)
    accept = 0.0
    for sp in (0, 1):
        used = half - sp
        for pi in (0, 1):
            for T in range(L):
                for pbar in (0, 1):
                    eps_neg = (pbar + sp + pi) % 2 == 1
                    t2 = T if eps_neg else (T + half) % L
                    t2 %= L
                    if t2 == 0:
                        continue
                    vs = half * (lg - 2) + math.gcd(t2, L) - half * sp
                    if not 0 <= vs <= vmax:
                        continue
                    if t2 % 2 == 0:
                        tr = 0
                    else:
                        r0 = t2 if t2 < half else L - t2
                        j = r0 if r0 < L // 4 else half - r0
                        tr = 0 if j == 1 else obs.index(j) + 1
                    accept += float(f[T, pbar, vs, used, 0, tr])
    return accept, m


def main():
    for L in (64, 128):
        acc, m = f_exact(L)
        pairs = PAIRS_EXACT.get(L) or totals_pairs(L)
        fsum = (2.0 ** m) * acc / pairs
        print(f"L={L}: orbits {m}, matching pairs {acc:,.0f}, "
              f"budget pairs {pairs:,.0f}", flush=True)
        print(f"  F-sum exact = {fsum:.6f}"
              + ("   (gate: subset enumeration gave 1.9897)"
                 if L == 64 else ""), flush=True)


if __name__ == "__main__":
    main()
