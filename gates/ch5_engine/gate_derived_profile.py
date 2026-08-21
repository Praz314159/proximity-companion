"""Gate: the mean-centered (derived) profile — the three pillars.

The derived ensembles (cores of fixed size, V-conditioned) sit at the
untilted center: rates (1/2, (n'-1)/4), z = 1. The mean-centered
profile proposition replaces the windowed machinery there by three
provable facts, pinned here at m = 32 and 64: (1) the fiber count is
within the interval bound (n'-1)m/4; (2) the dominant fiber carries
at least its pigeonhole share (the LLT lower bound for free); (3)
per-fiber tilts over the +-2 sigma bulk keep delta_tilt strictly
below 1 (asymptotically 1/3 + o(1) by top-class stratification; the
finite levels are certified by this table). Closed-form cross-pins
throughout (lesson: an unpinned DP hid a shadowing bug for an hour).
"""

GATE = {
    "labels": ["eng:centered", "eng:centeredprofile"],
    "notes": "mean-centered derived profile, three pillars at m=32,64: "
             "fiber count within (n'-1)m/4, dominant fiber >= pigeonhole "
             "share (LLT pin), per-fiber tilt delta strictly below 1 on "
             "the +-2 sigma bulk",
    "status": "PROVEN+GATED",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": [],
    "supersedes": [],
    "regenerate": "python3 gates/ch5_engine/gate_derived_profile.py",
}

import math
from collections import defaultdict


def fiber_hist(m, kappa):
    slots = list(range(1, m // 2))
    nu = [1 << ((e & -e).bit_length() - 1) for e in slots]
    dp = defaultdict(int)
    dp[(0, 0)] = 1
    for v in nu:
        for (c, V), cnt in list(dp.items()):
            if c < kappa:
                dp[(c + 1, V + 2 * v)] += cnt
    return {V: cnt for (c, V), cnt in dp.items() if c == kappa}


PINS = {32: (7, 18, 24, 0.970, 0.994, 0.770),
        64: (15, 50, 64, 0.736, 0.977, 0.401)}

for m, (kappa, nfib, mode_pin, llt_pin, cover_pin, dsup_pin) in PINS.items():
    n = m.bit_length() - 1
    hist = fiber_hist(m, kappa)
    tot = sum(hist.values())
    # closed-form cross-pin: total = C(m/2 - 1, kappa)
    assert tot == math.comb(m // 2 - 1, kappa), "DP total wrong"
    # pillar 1: fiber count within the interval bound
    assert len(hist) == nfib and len(hist) <= (n - 1) * m // 4, "P1"
    mean = sum(V * c for V, c in hist.items()) / tot
    sd = math.sqrt(sum((V - mean) ** 2 * c for V, c in hist.items()) / tot)
    mode = max(hist, key=hist.get)
    assert mode == mode_pin, "mode moved"
    # pillar 2: pigeonhole/LLT constant
    llt = hist[mode] * sd / tot
    assert abs(llt - llt_pin) < 5e-3 and hist[mode] >= tot / len(hist), "P2"
    # pillar 3: per-fiber tilts on the bulk
    bulk = [V for V in hist if abs(V - mean) <= 2 * sd]
    cover = sum(hist[V] for V in bulk) / tot
    worst = 0.0
    for V in bulk:
        lo, hi = -3.0, 3.0
        for _ in range(70):
            lam = (lo + hi) / 2
            mx = max(math.log(c) + lam * v for v, c in hist.items())
            Z = sum(math.exp(math.log(c) + lam * v - mx)
                    for v, c in hist.items())
            mV = sum(v * math.exp(math.log(c) + lam * v - mx)
                     for v, c in hist.items()) / Z
            lo, hi = (lam, hi) if mV < V else (lo, lam)
        xi = math.exp(2 * (lo + hi) / 2)
        worst = max(worst, (1 - xi + xi * xi) / (1 + xi + xi * xi))
    assert abs(cover - cover_pin) < 5e-3 and abs(worst - dsup_pin) < 5e-3
    assert worst < 1.0, "P3"
    print(f"m={m}: fibers={len(hist)} (bound {(n-1)*m//4}), mode={mode}, "
          f"LLT={llt:.3f}, bulk mass={cover:.3f}, sup delta={worst:.3f}")
    # the exact rate identity behind the criticality
    assert abs(mean - (2 * kappa * sum(
        (1 << ((e & -e).bit_length() - 1)) for e in range(1, m // 2))
        / (m // 2 - 1))) < 1e-9, "mean identity"
print("\nGATE PASS: the mean-centered profile's three pillars hold at "
      "both levels; delta_tilt bounded below 1 on the bulk")
