"""Stage 31 — the spiked-top-word identification (2202 + 2423 unified).

Every >2000 list-size word found at (32, 15, 17), p = 2130706433, is a
SPIKED TOP WORD, exact mod code:

    w = mu0 x^15 + mu16 x^31 + la delta_a + lb delta_{a+16}

with mu16/mu0 in mu_32 (a Theorem B_mult top-word ratio) and ONE
antipodal spike pair {a, a+16}:

  - L = 2423 (seed 114): ratio zeta_32^2, spikes {14, 30}, EQUAL
    weights (pure even-channel spike; matches the E* = single-impulse
    dissection of 2026-07-23);
  - L = 2202 (seed 53): ratio zeta_32^12, spikes {7, 23};
  - L = 2202 (seed 71): ratio zeta_32^30, spikes {7, 23};
    generic weight pairs, different between seeds — the L = 2202 level
    set has continuous weight freedom at fixed (ratio-class, pair).

Method (convention-safe, position space): canonical coefficients c_j of
the lift; interior degrees 16..30 must be pure spike contribution
(1/32)(la x_a^-j + lb x_b^-j) — solve (la, lb) from j = 16, 17, verify
j = 18..30 exactly; monomial weights read off c_15, c_31. The
impulse-rank of c_15..c_31 is 4 for all three words (order-2 interior
recurrence, exceptional indices at both boundary degrees).
"""
import json
import os
import sys

import vanish

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = [
    ("../data/record-words-s32/word_L2423_s114.json", 14, 2, True),
    ("../data/record-words-s32/word_L2202_s53.json", 7, 12, False),
    ("../data/record-words-s32/word_L2202_s71.json", 7, 30, False),
]


def dissect(path):
    """-> (pair_index a, la, lb, class index of mu16/mu0 or None)."""
    W = json.load(open(os.path.join(HERE, path)))
    p = W["p"]
    vs32 = vanish.VsSpace(p, 32, 15)
    dom = vs32.domain()
    n, ninv = 32, pow(32, p - 2, p)
    wt = vs32.word(vs32.syndrome(W["w"]))
    c = []
    for j in range(n):
        acc = 0
        for i, v in enumerate(wt):
            acc = (acc + v * pow(dom[i], (n - j) % n, p)) % p
        c.append(acc * ninv % p)

    for a in range(16):
        xai = pow(dom[a], p - 2, p)
        xbi = pow(dom[a + 16], p - 2, p)
        A = [[pow(xai, j, p), pow(xbi, j, p)] for j in (16, 17)]
        det = (A[0][0] * A[1][1] - A[0][1] * A[1][0]) % p
        if det == 0:
            continue
        dinv = pow(det, p - 2, p)
        t0, t1 = c[16] * n % p, c[17] * n % p
        la = (t0 * A[1][1] - t1 * A[0][1]) * dinv % p
        lb = (A[0][0] * t1 - A[1][0] * t0) * dinv % p
        if all((la * pow(xai, j, p) + lb * pow(xbi, j, p)) % p
               == c[j] * n % p for j in range(16, 31)):
            mu0 = (c[15] - ninv * (la * pow(xai, 15, p)
                                   + lb * pow(xbi, 15, p))) % p
            mu16 = (c[31] - ninv * (la * pow(xai, 31, p)
                                    + lb * pow(xbi, 31, p))) % p
            ratio = mu16 * pow(mu0, p - 2, p) % p
            cls = dom.index(ratio) if ratio in dom else None
            return a, la, lb, cls
    return None


def main():
    fails = 0
    for path, want_a, want_cls, want_equal in CASES:
        got = dissect(path)
        if got is None:
            print(f"[FAIL] {os.path.basename(path)}: no spike-pair model")
            fails += 1
            continue
        a, la, lb, cls = got
        ok = (a == want_a and cls == want_cls
              and (la == lb) == want_equal)
        print(f"[{'PASS' if ok else 'FAIL'}] {os.path.basename(path)}: "
              f"spikes {{{a},{a + 16}}} (expect {want_a}), "
              f"ratio zeta_32^{cls} (expect {want_cls}), "
              f"equal-weights {la == lb} (expect {want_equal})")
        fails += 0 if ok else 1
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
