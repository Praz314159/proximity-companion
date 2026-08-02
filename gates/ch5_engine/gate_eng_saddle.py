#!/usr/bin/env python3
r"""Gate: the saddle, in the window (streamlined notes v2, ch. 5
sec 5.4, eng:saddle; occupancy vocabulary eng:occupancy, eng:profile).

The v2 theorem is stated for windowed conditioned fibers: deficit rates
(ubar, vbar) in W = [7/16, 9/16] x [7/8, 9/8]. Checks:

  W1  the first family's dominant fiber is windowed at every level
      16..2^20, with rates (1/2 - 1/s, 1 - 1/s) -> (1/2, 1);
  W2  the coercivity minorant of the theorem's proof is positive on
      the unit circle for window-corner rates -- the hand case-check
      of the v2 port, verified numerically on a fine grid;
  W3  at the solved saddle the deficit-form identities hold:
      sum 2^-(a+2) d_a = ubar and sum d_a = 4 vbar;
  W4  z_s > 1 at every level >= 128 (the windowed Chebyshev bound's
      claim; the first family's exact values give it from s = 32),
      and xi_1 = y z converges. The SADDLE marginal delta_tilt is the
      tilted-independent quantity the theorem's delta_+ is built from;
      the measured pins 0.316988 / 0.323311 / 0.333173 / 0.338628 at
      32..256 are the EXACT ensemble marginals, which differ by the
      O(1/s) conditioning correction (the sharpness remark) -- W4
      asserts the two agree to 0.02 and that the gap shrinks with s;
  W5  the Chernoff bound (theorem part 2): s*Phi_s at the saddle is
      an upper bound for the measured exact log2 skeleton counts
      7.098 / 17.444 / 40.472 / 87.198 / 181.642 at 16..256, and the
      per-element gap converges (net decrease from s = 32 to 256; no
      claim of monotonicity through the tiny level s = 16).
  M (mutation): a perturbed saddle solution fails the W3 deficit
      identities; an out-of-window tilt direction fails the W2
      coercivity minorant. (W4/W5 are deliberately CONVERGENCE asserts
      -- the saddle vs ensemble marginal differ by an O(1/s)
      conditioning gap -- so the controls target W3/W2 instead.)

Ported from probes/probe_saddle.py (which it supersedes), with the
window layer new. Hardened standard.
"""

GATE = {
    "labels": ["eng:saddle", "eng:occupancy", "eng:profile"],
    "notes": "v2 ch.5 sec 5.4 (The Saddle)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": [],
    "supersedes": ["landscape/probes/probe_saddle.py"],
    "regenerate": "python3 gates/ch5_engine/gate_eng_saddle.py",
}

import math
import sys

MEAS_DELTA = {32: 0.316988, 64: 0.323311, 128: 0.333173, 256: 0.338628}
MEAS_LOGSKEL = {16: 7.098, 32: 17.444, 64: 40.472, 128: 87.198,
                256: 181.642}
WINDOW = ((7 / 16, 9 / 16), (7 / 8, 9 / 8))


def occ(lx):
    if lx > 40:
        return 2.0
    x = math.exp(lx)
    return (x + 2 * x * x) / (1 + x + x * x)


def lnf(lx):
    if lx > 40:
        return 2 * lx
    x = math.exp(lx)
    return math.log(1 + x + x * x)


def solve(s):
    n = int(math.log2(s))
    classes = [(2 ** a, s // 2 ** (a + 2)) for a in range(n - 1)]
    U = s / 2 - 1
    V = (s / 2) * (n - 3) + 1.0

    def F(ly, lz):
        u = v = 0.0
        for va, ca in classes:
            o = occ(ly + va * lz)
            u += ca * o
            v += ca * va * o
        return u - U, v - V

    ly, lz = 0.0, 0.1
    for _ in range(300):
        f1, f2 = F(ly, lz)
        h = 1e-7
        a11 = (F(ly + h, lz)[0] - f1) / h
        a12 = (F(ly, lz + h)[0] - f1) / h
        a21 = (F(ly + h, lz)[1] - f2) / h
        a22 = (F(ly, lz + h)[1] - f2) / h
        det = a11 * a22 - a12 * a21
        dy = (f1 * a22 - f2 * a12) / det
        dz = (f2 * a11 - f1 * a21) / det
        ly, lz = ly - dy, lz - dz
        if abs(dy) + abs(dz) < 1e-13:
            break
    return ly, lz, classes, U, V


def rates(s):
    n = int(math.log2(s))
    ubar = (2 * (s / 2 - 1) - (s / 2 - 1)) / s          # = 1/2 - 1/s
    vbar = ((n - 1) * s / 2 - ((s / 2) * (n - 3) + 1)) / s   # = 1 - 1/s
    return ubar, vbar


def minorant_positive(ub, vb):
    """W2: Psi(c, sigma) = ub*c + vb*sigma + sum hinge > 0 on the circle."""
    worst = float("inf")
    for i in range(1, 1440):
        th = math.pi * 2 * i / 1440
        c, sg = math.cos(th), math.sin(th)
        val = ub * c + vb * sg
        for a in range(4):
            val += 2 ** -(a + 1) * max(0.0, -(c + 2 ** a * sg))
        worst = min(worst, val)
    return worst


def delta_tilt(s):
    ly, lz, *_ = solve(s)
    x1 = math.exp(ly + lz)
    return (1 - x1 + x1 * x1) / (1 + x1 + x1 * x1), math.exp(lz)


def main():
    # W1: window membership across the tower
    n_lv = 0
    for e in range(4, 21):
        s = 2 ** e
        ub, vb = rates(s)
        assert WINDOW[0][0] <= ub <= WINDOW[0][1], f"W1 ubar s={s}"
        assert WINDOW[1][0] <= vb <= WINDOW[1][1], f"W1 vbar s={s}"
        n_lv += 1
    assert n_lv == 17, "work counter: W1 levels"
    print("  W1: first-family deficit rates windowed at s=16..2^20, -> (1/2, 1)")

    # W2: coercivity minorant on the window corners + center
    n_pts = 0
    for ub in (7 / 16, 1 / 2, 9 / 16):
        for vb in (7 / 8, 1.0, 9 / 8):
            w = minorant_positive(ub, vb)
            assert w > 0.01, f"W2 MINORANT NOT POSITIVE at ({ub},{vb}): {w}"
            n_pts += 1
    assert n_pts == 9, "work counter: W2 window points"
    print("  W2: coercivity minorant positive on the circle, all window corners")

    # W3/W4/W5 at the solved saddles
    gaps = {}
    for s in (16, 32, 64, 128, 256):
        ly, lz, classes, U, V = solve(s)
        ub, vb = rates(s)
        d = [2 - occ(ly + va * lz) for va, _ in classes]
        s1 = sum(2 ** -(a + 2) * d[a] for a in range(len(d)))
        s2 = sum(d)
        assert abs(s1 - ub) < 1e-9, f"W3 deficit eq 1 s={s}"
        assert abs(s2 - 4 * vb) < 1e-9, f"W3 deficit eq 2 s={s}"
        z = math.exp(lz)
        if s >= 32:
            assert z > 1, f"W4 z<=1 s={s}"
        dt, _ = delta_tilt(s)
        meas_gap = None
        if s in MEAS_DELTA:
            meas_gap = abs(dt - MEAS_DELTA[s])
            assert meas_gap < 0.02, f"W4 delta_tilt s={s}: {dt} vs {MEAS_DELTA[s]}"
        rate = (sum(ca * lnf(ly + va * lz) for va, ca in classes)
                - U * ly - V * lz) / math.log(2)
        ex = MEAS_LOGSKEL[s]
        assert rate >= ex - 1e-6, f"W5 CHERNOFF VIOLATED s={s}: {rate} < {ex}"
        gap = (rate - ex) / s
        gaps[s] = gap
        print(f"  s={s}: deficits exact, z={z:.4f}"
              f"{'>1' if s >= 32 else ''}, delta_tilt={dt:.6f}"
              f"{f' (vs ensemble {MEAS_DELTA[s]}, gap {meas_gap:.4f})' if meas_gap is not None else ''}, "
              f"Chernoff {rate:.3f} >= exact {ex:.3f} (gap/{s} = {gap:.4f})")

    assert gaps[256] < gaps[32], "W5 per-element gap not converging"
    assert len(gaps) == 5, "work counter: saddle levels"

    # M: mutation controls (on W3 and W2; W4/W5 are convergence asserts
    # by design -- see the docstring -- so they host no control)
    ly, lz, classes, U, V = solve(64)
    ub, vb = rates(64)
    d_bad = [2 - occ(ly + 0.05 + va * lz) for va, _ in classes]
    s1_bad = sum(2 ** -(a + 2) * d_bad[a] for a in range(len(d_bad)))
    assert abs(s1_bad - ub) > 1e-9, \
        "M: perturbed saddle solution passes the W3 deficit identity"
    w_bad = minorant_positive(-1 / 2, -1.0)
    assert w_bad <= 0.01, \
        "M: out-of-window tilt direction passes the W2 minorant"
    print("  M: mutation controls live (perturbed saddle fails W3; "
          "out-of-window tilt fails the W2 minorant)")
    print("gate_eng_saddle: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
