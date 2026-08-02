"""Stage 30 — the odd-channel composition identification (E4 headline).

The native record word at (32, 15, 17) (L = 2423, archived
../data/record-words-s32/word_L2423_s114.json) is a CONSTRUCTION: its canonical lift
fold-splits exactly as

    w(x) = E(x^2) + x * T(x^2)

with T = the Theorem B_mult top word of (16, 8) at class c = 1 (odd
channel supported on {y^7, y^15} with -gamma = zeta^1 in mu_16) and E a
dense even-channel word (all 8 folded syndrome coordinates active).
Diagnostic signature: the s=32 syndrome has support 10/17 = {0, odd, 16}
— interior even coordinates all vanish.

This gate pins the identification (found 2026-07-23 via vs.syndrome on
the archived word — the VsSpace API's first discovery).
"""
import json
import os
import sys

import vanish

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    W = json.load(open(os.path.join(HERE, "../data/record-words-s32/word_L2423_s114.json")))
    p = W["p"]
    vs32 = vanish.VsSpace(p, 32, 15)
    b = vs32.syndrome(W["w"])

    supp = [j for j, x in enumerate(b) if x != 0]
    ok = supp == [0, 1, 3, 5, 7, 9, 11, 13, 15, 16]
    print(f"[{'PASS' if ok else 'FAIL'}] syndrome support = "
          f"{{0, odd, 16}}: {supp}")

    wt = vs32.word(b)
    dom = vs32.domain()
    dom16 = vanish.VsSpace(p, 16, 7).domain()
    inv2 = pow(2, p - 2, p)
    we, wo = {}, {}
    for i in range(16):
        x = dom[i]
        y = x * x % p
        we[y] = (wt[i] + wt[i + 16]) * inv2 % p
        wo[y] = (wt[i] - wt[i + 16]) * pow(2 * x % p, p - 2, p) % p

    sinv = pow(16, p - 2, p)

    def coeffs(vec):
        out = []
        for j in range(16):
            acc = 0
            for i, v in enumerate(vec):
                acc = (acc + v * dom16[(16 - (i * j) % 16) % 16]) % p
            out.append(acc * sinv % p)
        return out

    co = coeffs([wo[y] for y in dom16])
    supp_o = [j for j, c in enumerate(co) if c != 0]
    ok2 = supp_o == [7, 15]
    print(f"[{'PASS' if ok2 else 'FAIL'}] odd channel support {{7, 15}}: "
          f"{supp_o}")

    gamma = (p - co[15]) * pow(co[7], p - 2, p) % p
    ok3 = pow(gamma, 16, p) == 1
    c = dom16.index((p - gamma) % p) if ok3 else None
    print(f"[{'PASS' if ok3 else 'FAIL'}] gamma in mu_16; "
          f"T = top word (16,8) class c = {c} (expect 1)")

    ce = coeffs([we[y] for y in dom16])
    supp_e = [j for j, cc in enumerate(ce) if cc != 0]
    ok4 = supp_e == list(range(8, 16))
    print(f"[{'PASS' if ok4 else 'FAIL'}] even channel dense on "
          f"degrees 8..15: {supp_e}")

    all_ok = ok and ok2 and ok3 and c == 1 and ok4
    print("ALL PASS" if all_ok else "FAILURES PRESENT")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
