"""s15 — Theorem B_mult gate (the multiplicative closed form, T1-T9).

Runs the full verification seam (landscape/theorem_b_mult.py): identity
chain, decode gates 810/715 at 65537, 810 at the accident prime 97, 429 at
F_61 AND F_31, closed form == solved kernel words (s=16, s=32/KB) mod RS,
additive specialization (70), empty list one radius deeper, clique
identity. Passing = every proof link of THEOREM-B-MULT-2026-07-21.md holds.
"""
import os
import subprocess
import sys

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from _lib import report

HERE = os.path.dirname(os.path.abspath(__file__))
GATE = os.path.join(HERE, "..", "..", "landscape", "verify_theorem_b_mult.py")


def main():
    r = subprocess.run([sys.executable, GATE],
                       cwd=os.path.dirname(GATE),
                       capture_output=True, text=True)
    ok = r.returncode == 0 and "ALL PASS" in r.stdout
    fails = [ln for ln in r.stdout.splitlines() if "[FAIL]" in ln]
    return report("s15_theorem_b_mult", [
        ("theorem gate exit 0 + ALL PASS", ok, f"rc={r.returncode}"),
        ("no individual FAIL lines", not fails, "; ".join(fails) or "none"),
    ])


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
