"""s18 — the SH -> stratified-rung-cut reduction pins (2026-07-22).

Pins the verified chain of SH-REDUCTION-2026-07-22.md on the two pinned
odd-cell extremals at (16,7,9): the ownership decomposition |Z| = sum
C(t_f,8) over Lambda_8, the antipodal strata of the cut, the stratified
bounds on each (F,Sg) class, |J_4|, and the deficit-1 stratum identity
Z^(3) = sum over cores of psi_Y-collision pairs. Full chain lives in
landscape/verify_sh_reduction.py; this gate re-runs it and pins the
headline numbers.
"""
import os
import subprocess
import sys

from common import report

LANDSCAPE = os.path.join(os.path.dirname(__file__), "..", "landscape",
                         "verify_sh_reduction.py")

PINS = [
    "L = 18, profile {9: 16, 10: 2}, classes {(3, 3): 16, (5, 0): 2}",
    "L0 |Z| = 404 = sum C(t_f,8) over Lambda_8 (L_8 = 188): PASS",
    "T3iv identity Z^(3) = 180 = sum collisions = 180: PASS",
    "L = 14, profile {9: 14}, classes {(1, 7): 4, (2, 5): 4, (3, 3): 5, (4, 1): 1}",
    "T3iv identity Z^(3) = 69 = sum collisions = 69: PASS",
    "ALL PASS",
]


def main():
    r = subprocess.run([sys.executable, LANDSCAPE], capture_output=True,
                       text=True)
    checks = [("verify_sh_reduction exits 0", r.returncode == 0,
               f"rc = {r.returncode}")]
    for pin in PINS:
        checks.append((f"pin: {pin[:58]}", pin in r.stdout, "present"
                       if pin in r.stdout else "MISSING"))
    ok = report("s18_sh_reduction", checks)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
