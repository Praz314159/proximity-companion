"""Probe: the box / M3 / mass layers, measured exactly at L = 32
(exponent campaign, step 6 -- the data for the three remaining
laws).

Over all budget & M1-passing pairs (31,788):
  BOX:  per-coordinate distribution of the integer address m[c],
        stratified by the coordinate's box type ({0,1} / {-1,0} /
        {-1,0,1} / {0}); measured box rate (gate 0.63823); the
        independence-product model vs truth (how much coordinate
        coupling the box law must carry).
  M3:   over box-hitting pairs: number of parity-admissible
        candidates vs whether any candidate solves exactly --
        the torsion-hit statistics (gate: solvable/box = 0.76715);
        fit P[hit | k candidates] = 1 - (1-q)^k.
  MASS: over solvable pairs: the exact solution count X (gate:
        mean 1.676), and the candidate-count statistics that drive
        the 2^a tail.
"""
import math
import sys
from collections import Counter, defaultdict

sys.path.insert(0, '.')
sys.path.insert(0, '../..')
from probe_m1_group import alpha_law
from probe_membership import (all_skeletons, budget_parities,
                              target_atoms, box_ranges,
                              realizations, exact_solution)

L, D = 32, 8
k = L // 4 - 1


def main():
    al = alpha_law(L)
    a8 = {j: [int(8 * x) for x in al[j]] for j in range(1, L)}
    box_types = Counter()
    m_by_type = defaultdict(Counter)
    per_coord_hit = defaultdict(lambda: [0, 0])
    n_m1 = n_box = n_solv = 0
    cand_hit = Counter()
    mass_dist = Counter()
    for sk in all_skeletons(L):
        p_, h_, sp = sk
        hset = set(h_)
        for pi, eps, t2 in budget_parities(L, *sk):
            n = target_atoms(L, *sk, t2)
            m8 = [0] * k
            for j, cnt in n.items():
                if cnt:
                    row = a8[j % L]
                    for c in range(k):
                        m8[c] += cnt * row[c]
            if any(x % 8 for x in m8):
                continue
            n_m1 += 1
            m = [x // 8 for x in m8]
            rng = box_ranges(L, h_)
            inbox = True
            for c in range(1, k + 1):
                lo, hi = rng[c]
                typ = (hi == 1, lo == -1)   # (c in H, L/2-c in H)
                m_by_type[typ][m[c - 1]] += 1
                hit = lo <= m[c - 1] <= hi
                per_coord_hit[typ][0] += hit
                per_coord_hit[typ][1] += 1
                if not hit:
                    inbox = False
            if not inbox:
                continue
            n_box += 1
            cands = list(realizations(L, p_, h_, sp,
                                      tuple(m), pi))
            hits = sum(1 for E in cands if exact_solution(L, E))
            cand_hit[(len(cands), hits > 0)] += 1
            if hits:
                n_solv += 1
                mass_dist[hits] += 1
    print(f"M1 pairs {n_m1} (gate 31,788); box {n_box} "
          f"rate {n_box / n_m1:.5f} (gate 0.63823); solvable "
          f"{n_solv} rate {n_solv / n_box:.5f} (gate 0.76715)")
    tot_mass = sum(x * c for x, c in mass_dist.items())
    print(f"solutions {tot_mass} (gate 26,084); mean mass "
          f"{tot_mass / n_solv:.4f} (gate 1.6759)")

    print("\nBOX: per-coordinate address marginals by box type")
    prod_model = 1.0
    for typ, cnt in sorted(m_by_type.items()):
        tot = sum(cnt.values())
        hitr = per_coord_hit[typ][0] / per_coord_hit[typ][1]
        name = {(False, False): 'neither {0}',
                (True, False): 'c in H {0,1}',
                (False, True): 'antip {−1,0}',
                (True, True): 'both {−1,0,1}'}[typ]
        top = ', '.join(f"{v}:{c / tot:.3f}"
                        for v, c in sorted(cnt.items())
                        if c / tot > 0.005)
        print(f"  {name:>14}: hit {hitr:.4f}  dist {top}")
        # independence model: expected count of coords of this type
        # per pair = total/n_m1
        prod_model *= hitr ** (per_coord_hit[typ][1] / n_m1)
    print(f"independence product model: {prod_model:.4f} "
          f"vs measured {n_box / n_m1:.4f}")

    print("\nM3: candidates vs hit")
    ks = sorted({kk for kk, _ in cand_hit})
    for kk in ks:
        yes = cand_hit[(kk, True)]
        no = cand_hit[(kk, False)]
        if yes + no:
            print(f"  candidates {kk:>3}: pairs {yes + no:>6}  "
                  f"P[hit] {yes / (yes + no):.4f}")
    print("\nMASS: distribution of X over solvable pairs")
    for x, c in sorted(mass_dist.items()):
        print(f"  X={x:>3}: {c}")


if __name__ == "__main__":
    main()
