"""Gate for the punctured-marked collision bound (eng:punctured).

Verifies, exactly, the ensemble-side claims of
notes/proximity_clean/PUNCTURED-MARKED-2026-08-05.md before the
section 5.6 fill is written:

  G1  puncture accounting: freezing a slot at the half state shifts the
      conditioned-fiber demands by exactly (1, nu_slot), the fiber
      identity holds (punctured count = full-product coefficient with
      the frozen factor), and the feasibility clamp V >= U survives
      puncturing on every nonempty fiber.
  G2  the Chernoff bound of eng:saddle at shifted demands: the exact
      fiber count is <= e^{s Phi_s(saddle)} at the window center, at
      puncture-shifted demands, and in the near-diagonal band.
  G3  the even-slot-freezing structure: on near-diagonal fibers
      (V - U <= gamma s), the even-slot deficit is <= V - U pointwise
      (the deficit identity), so the count is dominated by odd-slot
      freedom — the entropy collapse is structural, not numerical.
  G4  the crossover table: delta_tilt and Phi ratios of the working
      note, recomputed independently (golden-section on the exact
      finite-s free energy, no scipy).

The gate checks s = 32 only, while the theorem is stated for all
n >= 7 (s = 2^n); this is a single-level instance, not the range.

Fiber counts are exact coefficient extraction from
prod_e (1 + x z^{nu_e} + x^2 z^{2 nu_e}) — no enumeration.
"""

GATE = {
    "labels": ["eng:punctured", "eng:punctacct", "eng:saddle"],
    "notes": "punctured-marked collision bound at s=32: puncture "
             "accounting + clamp exact, Chernoff e^{s Phi_s} dominates "
             "exact fiber counts at shifted demands, even-slot deficit "
             "identity, crossover table re-derived",
    "status": "PROVEN+GATED",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": [],
    "supersedes": [],
    "regenerate": "python3 gates/ch5_engine/gate_punctured_marked.py",
}

import math
from collections import defaultdict

S = 32
N = S.bit_length() - 1                      # s = 2^n
SLOTS = list(range(1, S // 2))              # e = 1 .. s/2 - 1
NU = [1 << (e & -e).bit_length() - 1 for e in SLOTS]
assert sum(NU) == (N - 1) * S // 4


def fiber_counts(frozen=()):
    """Exact |Omega^{(U,V)}| for all (U, V), slots in `frozen` removed."""
    poly = defaultdict(int)
    poly[(0, 0)] = 1
    for e, nu in zip(SLOTS, NU):
        if e in frozen:
            continue
        new = defaultdict(int)
        for (u, v), c in poly.items():
            for t in (0, 1, 2):
                new[(u + t, v + nu * t)] += c
        poly = new
    return poly


def g(t):
    if t > 40:
        return 0.0
    if t < -40:
        return -2 * t                       # ln(e^{-2t}(1 + o(1)))
    return math.log(1 + math.exp(-t) + math.exp(-2 * t))


def phi_s(u, v, U, V, slots_nu):
    """The finite-s free energy F(u,v)/s of eng:saddle Step 1, exact."""
    total = -U * u - V * v
    for nu in slots_nu:
        t = u + nu * v
        total += 2 * t + g(t)               # f(t) = 2t + g(t)
    return total / S


def golden(h, lo, hi, iters=120):
    for _ in range(iters):
        m1 = lo + 0.381966 * (hi - lo)
        m2 = hi - 0.381966 * (hi - lo)
        if h(m1) < h(m2):
            hi = m2
        else:
            lo = m1
    return (lo + hi) / 2


def minimize2(f, _x0=None):
    """Nested golden-section (u inside, v outside): exact for strictly
    convex objectives, independent of scipy."""
    def inner(v):
        u = golden(lambda u: f([u, v]), -30.0, 30.0)
        return u, f([u, v])
    v = golden(lambda v: inner(v)[1], 1e-9, 30.0)
    u, F = inner(v)
    return (u, v), F


def chernoff(U, V, slots_nu):
    (u, v), F = minimize2(lambda x: phi_s(x[0], x[1], U, V, slots_nu),
                          [0.0, 0.5])
    return math.exp(S * F), u, v


full = fiber_counts()

# --- G1: puncture accounting -------------------------------------------
for e0 in (1, 2, 4, 8):                     # one slot per valuation class
    nu0 = NU[SLOTS.index(e0)]
    punct = fiber_counts(frozen=(e0,))
    for (U, V), c in punct.items():
        # fiber identity: punctured fiber at free demands (U, V) is the
        # full ensemble's count of configurations with t_{e0} = 1 at
        # total demands (U + 1, V + nu0); verify via the complementary
        # frozen states t = 0 and t = 2
        assert full[(U + 1, V + nu0)] == (punct[(U, V)]
                                          + punct.get((U + 1, V + nu0), 0)
                                          + punct.get((U - 1, V - nu0), 0)), \
            f"fiber identity fails at e0={e0}, (U,V)=({U},{V})"
    # feasibility clamp: every nonempty punctured fiber has V >= U
    assert all(V >= U for (U, V), c in punct.items() if c > 0), \
        f"feasibility clamp fails at e0={e0}"
print(f"G1 PASS: puncture accounting exact at one slot per valuation "
      f"class; clamp holds on every nonempty fiber")

# --- G2: Chernoff at center, shifted, and near-diagonal demands --------
U0, V0 = 15, 30                             # deficit rates (1/2, 1+1/16)
checks = 0
for frozen, (U, V) in [((), (U0, V0)),                       # center
                       ((8,), (U0 - 1, V0 - 8)),             # top-class shift
                       ((4, 12), (U0 - 2, V0 - 8)),          # two mid shifts
                       ((), (18, 20)),                       # near-diagonal
                       ((8,), (16, 17))]:                    # shifted + n.d.
    slots_nu = [nu for e, nu in zip(SLOTS, NU) if e not in frozen]
    counts = fiber_counts(frozen)
    exact = counts.get((U, V), 0)
    if exact == 0:
        continue
    bound, u, v = chernoff(U, V, slots_nu)
    assert exact <= bound * (1 + 1e-9), \
        f"Chernoff fails at frozen={frozen}, (U,V)=({U},{V}): " \
        f"{exact} > {bound:.1f}"
    checks += 1
print(f"G2 PASS: exact fiber count <= e^(s Phi_s) at {checks} demand "
      f"points (center / top-class puncture / double puncture / "
      f"near-diagonal / both)")

# --- G3: the deficit identity on near-diagonal fibers ------------------
# V - U = sum (nu_e - 1) t_e ... rewritten on deficits:
# (Vmax - V) - (Umax - U) = sum (nu_e - 1)(2 - t_e) >= even-slot deficit.
Umax, Vmax = 2 * len(SLOTS), 2 * sum(NU)
for (U, V), c in full.items():
    if c == 0:
        continue
    dv_du = (Vmax - V) - (Umax - U)
    assert dv_du >= 0, "deficit identity sign"
# structural check: at near-diagonal demands the even-slot deficit is
# capped by dv_du pointwise, so freedom concentrates on odd slots
import itertools
gamma_band = [(U, V) for (U, V), c in full.items()
              if c > 0 and 0 <= (Vmax - V) - (Umax - U) <= 2]
sampled = 0
for U, V in gamma_band[:6]:
    dv_du = (Vmax - V) - (Umax - U)
    # enumerate even-slot configurations only (7 even slots, 3^7 small):
    # every config on the fiber must have even-slot deficit <= dv_du
    evens = [(e, nu) for e, nu in zip(SLOTS, NU) if nu > 1]
    for tv in itertools.product((0, 1, 2), repeat=len(evens)):
        edef = sum((nu - 1) * (2 - t) for (e, nu), t in zip(evens, tv))
        if edef > dv_du:
            # no completion by odd slots can land on (U, V): odd slots
            # have nu = 1 and contribute 0 to the difference
            u_rest = U - sum(tv)
            v_rest = V - sum(nu * t for (e, nu), t in zip(evens, tv))
            assert v_rest != u_rest or not (0 <= u_rest <= 16), \
                f"even-deficit cap violated at ({U},{V})"
    sampled += 1
print(f"G3 PASS: even-slot deficit <= (V-U deficit gap) pointwise on "
      f"{sampled} near-diagonal fibers — the collapse is structural")

# --- G4: the crossover table, independently ----------------------------
def saddle_inf(ub, vb, amax=50):
    def f(x):
        u, v = x
        return ub * u + vb * v + sum(2.0 ** -(a + 2) * g(u + 2.0 ** a * v)
                                     for a in range(amax))
    (u, v), F = minimize2(f, [0.0, 0.5])
    xi = math.exp(u + v)
    return F, (1 - xi + xi * xi) / (1 + xi + xi * xi)

F0, d0 = saddle_inf(0.5, 1.0)
pins = {1.0: (0.5168, 0.3442), 0.8: (0.4768, 0.3721),
        0.625: (0.3704, 0.4915), 0.52: (0.1290, 0.8609)}
for vb, (F_pin, d_pin) in pins.items():
    F, d = saddle_inf(0.5, vb)
    assert abs(F - F_pin) < 5e-4 and abs(d - d_pin) < 5e-4, \
        f"crossover pin fails at vb={vb}: F={F:.4f} d={d:.4f}"
print(f"G4 PASS: crossover table re-derived independently "
      f"(golden-section, no scipy); Phi0={F0:.4f} delta0={d0:.4f}")

print("\nALL GATES PASS")
