"""Stage 45 — the shell-fold reduction at s=32, instrument-verified
(notes sec:band-identity / the SBC reframing).

Dataset-gated checks over the pod strata runs (CloudEngine
strata_counts, pins gated) and the fold-formula predictions:

  1. GENERIC LAMBDA (two independent random weight-points,
     sf32_strata_generic.json): the measured r-level cut strata
     equal the fold formula Z^(F) = 2^(h-1) x #{(D,S) at level 16:
     (prod_D y)^2 prod_S y = gamma^2} EXACTLY, every stratum, zero
     free parameters — and are identical across the two lambdas
     (shell constancy).
  2. SIGN-FLIP (sf32_strata.json): measured = prediction
     (shell + member corrections from the complete anatomy) + a
     POSITIVE localized excess (+23,752 total, 0.5%) = the
     special-point near-member enhancement at the cell's most
     resonant lambda.
  3. Consistency with history: the stored shootout bound at F=5
     (181,968) equals measured Z^(5)/7 = 1,273,776/7 exactly.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, '..', 'data', 'record-words-s32')

FOLD = [0, 8192, 174080, 958464, 1809024, 1253120, 320160, 21000,
        405]
PRED_SF = {1: 8576, 2: 178400, 3: 969216, 4: 1822624, 5: 1267056,
           6: 330736, 7: 23952, 8: 495}


def main():
    g = json.load(open(os.path.join(D, 'sf32_strata_generic.json')))
    z0 = g['trial0']['Z_r']
    z1 = g['trial1']['Z_r']
    ok1 = z0 == z1 == FOLD

    s = json.load(open(os.path.join(D, 'sf32_strata.json')))['Z_r']
    exc = {F: s[F] - PRED_SF[F] for F in PRED_SF}
    ok2 = all(v >= 0 for v in exc.values()) and \
        sum(exc.values()) == 23752

    sh = json.load(open(os.path.join(
        HERE, '..', 'data', 'certificate-shootout',
        'results.json')))
    b5 = sh['machine1']['2674 (record, class 0, weights '
                        '-4/+4)']['5']['bound']
    ok3 = b5 * 7 == s[5] == 1273776

    checks = [("generic lambda: strata == fold formula EXACTLY, "
               "both trials", ok1),
              ("sign-flip: positive localized excess +23752 "
               "(special-point shell)", ok2),
              ("shootout F=5 bound consistent with measured "
               "strata", ok3)]
    fails = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        fails += 0 if ok else 1
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
