"""Stage 65 — the coherence square measured: transport commutes with
descent up to an explicit unit-valued twist (the suite's queried
center, piece 5; notes: fig:sd-coherence-square).

The square: sigma_m (cell transport) vs psi_2 (the fold machinery)
on the census data at 32 -> 16. On exponents it commutes trivially;
the machinery content is the CHOICES (slot representatives,
reference sides, canonical units). Measured here, exactly in
Z[zeta_32] via the vanish ring engine:

  C1 (combinatorics): the slot data of mE is the twist-transformed
      slot data of E, with side law  side' = side XOR tau,
      tau_m(e) = [m e mod 32 > 16]  (independent of side).
  C2 (values): A(mE) = sigma_m(A(E)) exactly.
  C3 (THE TWIST IDENTITY): the standardized unit products obey
      U(mE) = sigma_m(U(E)) * prod_{tau=1} u_{slot'} exactly:
      the square commutes with an explicit fold-unit cocycle as its
      failure term -- sharper than the 'up to torsion' hypothesis.
  C4 (census level): the 1,250-fiber is sigma_m-stable with the
      stage-55 orbit census (113 orbits) reproduced.

Population: the full fiber of 4 (1,250 members) x all 16 odd m.
"""
import sys
from collections import Counter

sys.path.insert(0, '..')
import vanish  # noqa: E402

P = 2130706433
H1, H2 = list(range(1, 16)), list(range(17, 32))


def slots(E):
    """(pairs, halves) with halves = {slot: side}."""
    s = set(E)
    pairs, halves = set(), {}
    for e in range(1, 16):
        lo, hi = e in s, (e + 16) in s
        if lo and hi:
            pairs.add(e)
        elif lo or hi:
            halves[e] = int(hi)
    return pairs, halves


def unit_product(halves):
    acc = vanish.Cyclo.monomial(32, 0)
    for slot, side in halves.items():
        if side:
            acc = acc.mul(vanish.fold_unit(32, slot))
    return acc


def main():
    members = vanish.valuemap_fiber_members(
        P, 32, H1, H2, 16, 0, 1, 4, 2000)
    ok_count = len(members) == 1250

    odd_ms = list(range(1, 32, 2))
    c1 = c2 = c3 = True
    for E in members:
        pairs, halves = slots(E)
        aE = vanish.Cyclo.prod_one_minus(32, E)
        uE = unit_product(halves)
        for m in odd_ms:
            mE = sorted(m * e % 32 for e in E)
            mpairs, mhalves = slots(mE)
            # C1: combinatorial transport law
            pred_pairs = {m * e % 16 if m * e % 16 else 16
                          for e in pairs}
            pred_pairs = {x if x < 16 else 16 for x in pred_pairs}
            pred_halves = {}
            for slot, side in halves.items():
                me = m * slot % 32
                tau = int(me > 16)
                pred_halves[me % 16] = side ^ tau
            c1 &= (mpairs == {m * e % 16 for e in pairs}
                   and mhalves == pred_halves)
            # C2: value equivariance, exact
            c2 &= vanish.Cyclo.prod_one_minus(32, mE) == aE.galois(m)
            # C3: the twist identity, exact
            twist = vanish.Cyclo.monomial(32, 0)
            for slot, side in halves.items():
                me = m * slot % 32
                if me > 16:
                    twist = twist.mul(vanish.fold_unit(32, me % 16))
            c3 &= unit_product(mhalves) == uE.galois(m).mul(twist)

    # C4: orbit census
    seen, orbit_sizes = set(), Counter()
    fib = {tuple(E) for E in members}
    stable = True
    for E in members:
        for m in odd_ms:
            stable &= tuple(sorted(m * e % 32 for e in E)) in fib
        t = tuple(E)
        if t in seen:
            continue
        orb = {tuple(sorted(m * e % 32 for e in E)) for m in odd_ms}
        seen |= orb
        orbit_sizes[len(orb)] += 1
    c4 = stable and sum(orbit_sizes.values()) == 113 \
        and dict(orbit_sizes) == {2: 3, 4: 11, 8: 48, 16: 51}

    checks = [
        ("fiber retrieved: 1,250 members", ok_count),
        ("C1 slot combinatorics transport with side law "
         "side' = side XOR [me mod 32 > 16]", c1),
        ("C2 value equivariance A(mE) = sigma_m(A(E)), exact in "
         "Z[zeta_32]", c2),
        ("C3 THE TWIST IDENTITY U(mE) = sigma_m(U(E)) * "
         "prod_{pushed} u_{slot'}: exact unit-valued cocycle", c3),
        ("C4 fiber sigma_m-stable; orbit census 113 = "
         "{2:3, 4:11, 8:48, 16:51} (stage 55)", c4),
    ]
    fails = 0
    for name, okc in checks:
        print(f"[{'PASS' if okc else 'FAIL'}] {name}")
        fails += not okc
    print("ALL PASS" if not fails else f"{fails} FAILURES")
    return fails


if __name__ == "__main__":
    sys.exit(main())
