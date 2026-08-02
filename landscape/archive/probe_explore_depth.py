"""Exploration B: the spectrum's depth-decay law at L = 64 — |S| per
character order (which cascade layer's dual the character probes)."""
import math, sys
import numpy as np
sys.path.insert(0, '.')
from probe_m1_spectrum import spectrum_64, h_group, a8_rows

def main():
    reps, S, H, gens = spectrum_64()
    D = 8
    total = 3_049_510_275_016
    # character order = lcm of orders of its values on generators
    orders = []
    for hp in reps:
        o = 1
        for g in gens:
            v = sum(a * b for a, b in zip(hp, g)) % D
            if v:
                o = max(o, D // math.gcd(v, D))
        orders.append(o)
    orders = np.array(orders)
    mags = np.abs(S) / total
    print("\n== |S|/total by character order ==")
    for o in (1, 2, 4, 8):
        m = mags[orders == o]
        if len(m):
            print(f"order {o}: count {len(m):>5}  max {m.max():.5f}  "
                  f"mean {m.mean():.6f}  sum {m.sum():.4f}")
    # signed sums per order class (contribution to corr)
    print("\n== signed contribution to corr by order ==")
    for o in (1, 2, 4, 8):
        c = S[orders == o].sum().real / total
        print(f"order {o}: {c:+.5f}")


if __name__ == "__main__":
    main()
