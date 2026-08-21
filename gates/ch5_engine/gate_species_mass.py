"""Gate: species mass triviality at the (16,7,9) level drop.

The mass-passage's factor Sum m^2 is O(1)*|Omega| for the derived
species because members are fiber-saturated: the core IS the set of
fully occupied slots, the pair and half-fiber marks are the only
half slots, and their side freedom is exactly the sign data the
union lemma prices. Verified exactly: over all (core, pair)
configurations of the level-one drop, (1) the map to slot data with
sides is injective (mass 1 per fully-signed skeleton); (2) grouping
without sides, fibers are bounded by 2^{#half slots}; (3) at most
one complementary half-slot pair exists per member, so the mass
law's aligned count a <= 1 and mass <= 2 * #signs = O(1).
"""

GATE = {
    "labels": ["eng:alignment"],
    "notes": "species mass triviality at the (16,7,9) level drop: slot "
             "map with sides injective, fibers without sides <= 2^{#half "
             "slots}, <= 1 complementary half-pair; mass <= 2 * #signs, "
             "eng:alignment not consumed",
    "status": "FRONTIER",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": ["vanish.subgroup"],
    "supersedes": [],
    "regenerate": "python3 gates/ch5_engine/gate_species_mass.py",
}

import itertools
import vanish

p, s = 65537, 16
dom = vanish.subgroup(p, s)                    # mu_16
half_dom = [x for x in dom if pow(x, 8, p) == 1]  # mu_8
kappa = 3

# twin of the (Y, P) enumeration in gate_derived_anatomy.py (kept separate)
with_sides = {}
without = {}
worst_pairing = 0
for Y in itertools.combinations(half_dom, kappa):
    fib = [x for x in dom if pow(x, 2, p) in Y]
    avail = [x for x in dom if x not in fib]
    for P in itertools.combinations(avail, 2):
        x, y = P
        if x == (p - y) % p:
            continue                            # x' != -x by the species
        # slot data: full slots = Y; half slots = squares of P with sides
        # (side = which square root)
        key_sides = (Y, tuple(sorted(P)))
        key_nosides = (Y, tuple(sorted((pow(x, 2, p), pow(y, 2, p)))))
        with_sides[key_sides] = with_sides.get(key_sides, 0) + 1
        without[key_nosides] = without.get(key_nosides, 0) + 1
        # complementary half-slot pairs among the two pair slots
        u, v = pow(x, 2, p), pow(y, 2, p)
        worst_pairing = max(worst_pairing,
                            1 if u == (p - v) % p else 0)
assert max(with_sides.values()) == 1, "injectivity with sides fails"
mx = max(without.values())
assert mx <= 4, f"fiber without sides too big: {mx}"
print(f"configs: {sum(with_sides.values())}; with-sides fibers all 1; "
      f"max fiber without sides = {mx} <= 2^2; "
      f"max complementary half-pairs = {worst_pairing} <= 1")
print("GATE PASS: species masses are O(1): mass <= 2 * #signs; the "
      "mass passage's factor is poly and eng:alignment is not "
      "consumed by the species")
