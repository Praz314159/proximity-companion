"""Probe: the box / M3 / mass layer statistics at L = 64, by
backward sampling (exponent campaign, step 7).

Same statistics as probe_layer_laws32, but at 64 the M1-passing
ensemble (3.01e9 pairs) is sampled, not enumerated: draw uniform
budget pairs with the S3 backward sampler, filter M1 by the exact
integer congruence, then measure on the survivors:
per-coordinate address marginals and tails (box), the candidate
count k and hit statistics (M3), the solution count X (mass).
Gates (exact, from S4): box rate 0.43110, solvable/box 0.53575,
mean mass over solvable 5.4003; plus the k >= 2 => X = k/2 law
observed at 32.
"""
import math
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, '../..')
from probe_m1_group import alpha_law
from probe_n128_sample import dp_layers, pass_combos, sample_pairs
from probe_membership import (box_ranges, realizations,
                              exact_solution)

L, D = 64, 8
half, quarter, lg = 32, 16, 6
k = L // 4 - 1
N_SAMPLE = 20_000_000
SEED = 20260729


def main():
    al = alpha_law(L)
    A8 = np.array([[int(8 * x) for x in al[j]] for j in range(1, L)],
                  dtype=np.int64)
    rng = np.random.default_rng(SEED)
    print("building DP layers...", flush=True)
    layers = dp_layers(L)
    combos = pass_combos(L, layers)
    print("sampling...", flush=True)
    box_types = Counter()
    m_by_type = defaultdict(Counter)
    per_coord_hit = defaultdict(lambda: [0, 0])
    n_m1 = n_box = n_solv = 0
    cand_hit = Counter()
    mass_dist = Counter()
    chunk = 2_000_000
    for lo in range(0, N_SAMPLE, chunk):
        n = min(chunk, N_SAMPLE - lo)
        ch, sp, pi = sample_pairs(L, layers, combos, n, rng)
        isP, isH = ch == 1, ch == 2
        slots = np.arange(1, half)
        T = (2 * (isP * slots).sum(1) + (isH * slots).sum(1)) % L
        p = isP.sum(1)
        eps = np.where((p + sp + pi) % 2 == 0, 1, -1)
        t2 = np.where(eps == -1, T, (T + half) % L).astype(np.int64)
        N = np.zeros((n, L - 1), dtype=np.int16)
        N[:, half - 1] += (lg - 2) - sp.astype(np.int16)
        N[np.arange(n), t2 - 1] += 1
        for e in range(1, half):
            N[isP[:, e - 1], (2 * e) % L - 1] -= 1
            N[isH[:, e - 1], e - 1] -= 1
        m8 = np.rint(N.astype(np.float64) @ A8.astype(np.float64)
                     ).astype(np.int64)
        ok = (m8 % 8 == 0).all(1)
        for i in np.flatnonzero(ok):
            n_m1 += 1
            m = [int(x) // 8 for x in m8[i]]
            p_ = tuple(slots[isP[i]])
            h_ = tuple(slots[isH[i]])
            spi, pii = int(sp[i]), int(pi[i])
            rng_ = box_ranges(L, h_)
            inbox = True
            for c in range(1, k + 1):
                lo_, hi_ = rng_[c]
                typ = (hi_ == 1, lo_ == -1)
                m_by_type[typ][m[c - 1]] += 1
                hit = lo_ <= m[c - 1] <= hi_
                per_coord_hit[typ][0] += hit
                per_coord_hit[typ][1] += 1
                if not hit:
                    inbox = False
            if not inbox:
                continue
            n_box += 1
            cands = list(realizations(L, p_, h_, spi, tuple(m), pii))
            hits = sum(1 for E in cands if exact_solution(L, E))
            cand_hit[(len(cands), hits > 0)] += 1
            if hits:
                n_solv += 1
                mass_dist[hits] += 1
        print(f"  {lo + n:,} sampled; M1 so far {n_m1}", flush=True)

    print(f"\nM1 sampled {n_m1}; box rate {n_box / n_m1:.4f} "
          f"(exact 0.43110); solvable/box {n_solv / n_box:.4f} "
          f"(exact 0.53575)")
    tot_mass = sum(x * c for x, c in mass_dist.items())
    print(f"mean mass over solvable {tot_mass / n_solv:.3f} "
          f"(exact 5.4003)")
    print("\nBOX: per-coordinate marginals by type")
    for typ, cnt in sorted(m_by_type.items()):
        tot = sum(cnt.values())
        hitr = per_coord_hit[typ][0] / per_coord_hit[typ][1]
        name = {(False, False): 'neither', (True, False): 'c in H',
                (False, True): 'antip', (True, True): 'both'}[typ]
        top = ', '.join(f"{v}:{c / tot:.3f}"
                        for v, c in sorted(cnt.items())
                        if c / tot > 0.004)
        print(f"  {name:>8}: hit {hitr:.4f}  dist {top}")
    print("\nM3: candidates vs hit")
    for kk in sorted({a for a, _ in cand_hit}):
        yes, no = cand_hit[(kk, True)], cand_hit[(kk, False)]
        if yes + no:
            print(f"  k={kk:>3}: pairs {yes + no:>6}  "
                  f"P[hit] {yes / (yes + no):.4f}")
    print("\nMASS: X distribution")
    for x, c in sorted(mass_dist.items()):
        print(f"  X={x:>3}: {c}")


if __name__ == "__main__":
    main()
