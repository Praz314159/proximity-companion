"""Stage 54 — the character-sum instrument, gated and pinned
(design/character_sums.md v0; dataset value-spectrum-s32).

Recomputes the complete multiplicative spectrum of the shell value
map at the two probe primes and pins the findings:

  1. Gates: Parseval exact; the factorization identity (the design
     doc's central formula) reproduces FFT values on sampled
     characters; total mass S(1) = Z = 4,544,445; image sizes
     match the stage-53 pins (96,765 / 191,178).
  2. NOT square-root cancelling: spectral gaps 1,915,936 /
     2,150,992 (~0.42 / 0.47 of Z, ~900 / 1000 sqrt(Z)) — naive
     Weil-style maximum bounds are the WRONG theory target.
  3. Resonance is RARE: outliers above (0.25, 0.1, 0.05, 0.01) Z
     number (2, 36, 104, 584) at p = 100,129 and (14, 130, 326,
     1746) at p = 299,969 — the right target is an outlier-count
     (large-sieve) bound; second moments 568,686,411 / 471,473,005
     (2.7x / 6.4x the Poisson baseline, concentrated in the
     outliers, consistent with the measured better-than-Poisson
     coverage).
  4. LOCALIZATION for the A-map: max fiber = 1,250 attained at
     v = 4 at BOTH primes — p-independent, a characteristic-zero
     fact (75x the average fiber 16.5), fresh support for the
     valuation-stratification route.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from value_spectrum import spectrum  # noqa: E402

PINS = {
    100129: dict(second_moment=568686411, gap=1915936,
                 outliers={'0.01': 584, '0.05': 104,
                           '0.1': 36, '0.25': 2},
                 image=96765),
    299969: dict(second_moment=471473005, gap=2150992,
                 outliers={'0.01': 1746, '0.05': 326,
                           '0.1': 130, '0.25': 14},
                 image=191178),
}


def main():
    fails = 0
    for p, pin in PINS.items():
        r = spectrum(p)
        ok = (r['parseval_ok'] and r['factorization_ok']
              and r['S0'] == 4544445
              and r['image_size'] == pin['image']
              and r['second_moment'] == pin['second_moment']
              and round(r['max_gap']) == pin['gap']
              and r['outliers_above_frac_of_Z'] == pin['outliers']
              and r['max_fiber'] == 1250
              and r['argmax_fiber'] == 4)
        print(f"[{'PASS' if ok else 'FAIL'}] p = {p:,}: gates ok, "
              f"gap = {r['max_gap']:.0f} "
              f"({r['max_gap'] / 4544445:.3f} Z), outliers "
              f"{r['outliers_above_frac_of_Z']}, max fiber "
              f"{r['max_fiber']:,} at v = {r['argmax_fiber']}")
        fails += not ok
    print("ALL PASS" if not fails else f"{fails} FAILURES")
    return fails


if __name__ == "__main__":
    sys.exit(main())
