"""s16 — top-cut certification pins (the audited Rust kernel).

Pins the exhaustive sparse-strata maxima of TOP-CUT-2026-07-21.md against
vanish.cut_max_sparse, and the exceeders' codeword counts by decode:
  - trinomial supp (1,2,6): 698 at p = 257, 113, 97 (the ratio family);
    its argmax word decodes to L = 204 with the agreement-12 rider
  - 4-sparse supp (1,3,5,7) @ 97: 3074 (antipodal-pair bumps), L = 72
  - 5-sparse supp (1,2,3,5,7) @ 97: 3074 (same monsters re-expressed)
"""
import sys
from collections import Counter

import numpy as np
import vanish
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from _lib import report


def decode_L_profile(p, sup, coeffs, r=8, k=7):
    dom = vanish.subgroup(p, 16)
    b = [0] * 9
    b[sup[0]] = coeffs[0]
    for sidx, v in zip(sup[1:], coeffs[1:]):
        b[sidx] = v
    w = vanish.word_from_syndrome(p, list(dom), r, [int(x) % p for x in b])
    members = vanish.list_decode(p, list(dom), k, list(w), r)
    agree = (members.astype(np.int64)
             == np.array(w, dtype=np.int64)[None, :]).sum(axis=1)
    return len(members), dict(sorted(Counter(agree.tolist()).items()))


def main():
    checks = []
    for p in (257, 113, 97):
        mx, _ = vanish.cut_max_sparse(p, vanish.subgroup(p, 16), 8, [1, 2, 6])
        checks.append((f"trinomial (1,2,6) @ {p} == 698", int(mx) == 698, f"got {mx}"))
    mx, cf = vanish.cut_max_sparse(97, vanish.subgroup(97, 16), 8, [1, 2, 6])
    L, prof = decode_L_profile(97, (1, 2, 6), [int(c) for c in cf])
    checks.append(("trinomial argmax decodes to the ratio family L=204",
                   L == 204 and prof.get(12, 0) == 1, f"L={L} prof={prof}"))
    mx4, cf4 = vanish.cut_max_sparse(97, vanish.subgroup(97, 16), 8, [1, 3, 5, 7])
    checks.append(("4-sparse (1,3,5,7) @ 97 == 3074", int(mx4) == 3074, f"got {mx4}"))
    L4, prof4 = decode_L_profile(97, (1, 3, 5, 7), [int(c) for c in cf4])
    checks.append(("bump-word exceeder: L=72, one agreement-14 rider",
                   L4 == 72 and prof4.get(14, 0) == 1, f"L={L4} prof={prof4}"))
    mx5, _ = vanish.cut_max_sparse(97, vanish.subgroup(97, 16), 8, [1, 2, 3, 5, 7])
    checks.append(("5-sparse (1,2,3,5,7) @ 97 == 3074 (known monster only)",
                   int(mx5) == 3074, f"got {mx5}"))
    return report("s16_topcut_certify", checks)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
