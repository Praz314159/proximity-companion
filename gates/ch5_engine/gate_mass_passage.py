"""Gate: the mass-weighting passage (D1) — Lemma M's bookkeeping.

Pins the two computations behind section 5.4's From Pairs to Members
block: (1) the exact mass moments of the (16,7,9) dominant fiber
under worst-case alignment (the measured near-triviality of masses);
(2) the Phi_mass per-pair correction across the window, showing the
worst-case alignment envelope exceeds the exponent slack, the
insufficiency that forces the alignment-rarity hypothesis
(eng:alignment). The pinned values (57, 66, 90) are this gate's own
computed numbers, not figures quoted in the chapter; a pass does not
certify the passage closed (that is eng:alignment's job).
"""

GATE = {
    "labels": ["eng:masspassage", "eng:alignment"],
    "notes": "mass-weighting passage (D1) pins: dominant (16,7,9) fiber "
             "|Omega|=57, Sum m<=66, Sum m^2<=90 under worst alignment; "
             "Phi_mass correction exceeds the exponent slack, so closure "
             "needs eng:alignment",
    "status": "FRONTIER",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": [],
    "supersedes": [],
    "regenerate": "python3 gates/ch5_engine/gate_mass_passage.py",
}

import itertools
import math

# --- 1. the (16,7,9) dominant fiber, worst-case alignment ---------
NU = {1: 1, 2: 2, 3: 1, 4: 4, 5: 1, 6: 2, 7: 1}
PAIRS = [(1, 7), (2, 6), (3, 5)]        # slot 4 = s/4, torsion
U0, V0 = 6, 8                            # center demands (1/2, 1)

fib = E = M2 = 0
for t in itertools.product((0, 1, 2), repeat=7):
    tt = dict(zip(range(1, 8), t))
    if sum(t) != U0 or sum(NU[e] * tt[e] for e in tt) != V0:
        continue
    A = sum(1 for c, d in PAIRS if tt[c] == 1 and tt[d] == 1)
    fib += 1
    E += 2 ** max(A - 1, 0)
    M2 += 4 ** max(A - 1, 0)
assert (fib, E, M2) == (57, 66, 90), f"fiber pins moved: {fib},{E},{M2}"
print(f"PIN 1: dominant fiber |Omega|=57, Sum m<=66, Sum m^2<=90 "
      f"(inflation 1.16/1.58 under worst-case alignment)")

# --- 2. Phi_mass correction vs the exponent slack ------------------
# the punctured exponent theta: origin unrecorded. No gate derives
# it (gate_eng_saddle.py and gate_punctured_marked.py carry no theta);
# the closest trace is the working note PUNCTURED-MARKED-2026-08-05.md,
# whose crossover table gives the plain theta ~ 0.92 with the covering
# exponent theta' "slightly above" it. Treat 0.929 as a recorded pin.
theta_p = 0.929
slack = 1 - theta_p
worst = 0.0
for xi in (0.48, 0.64, 0.80, 0.99, 1.10):
    beta = math.log(1 + 3 * xi**2 / (1 + xi + xi**2) ** 2) \
        / (2 * math.log(1 + xi + xi**2))
    worst = max(worst, beta / slack)
assert worst > 1.5, "insufficiency verdict changed; re-derive"
print(f"PIN 2: worst-case beta exceeds the slack by {worst:.2f}x "
      f"across the window — the passage does not close without "
      f"alignment rarity (eng:alignment)")
print("\nGATE PASS: both computations pinned")
