"""Stage 59 — Hypothesis J derived at the base rung (16 -> 8)
(prop:hypj-base, notes sec:induction-draft).

The sign-flip syndrome is b = (1/2)(1,0,-1,0,-1,0,-1,0,1): the odd
slices vanish identically and the even slices have the constant
gap phi_0 - phi_2 = 2. Consequences, all derived and audited here
against the semantic (firing-based) joint sets:

  1. J_F = 0 for F <= 2: phi_0 - phi_2 = 2 != 0 identically.
  2. J_3 = 2: the joint law is prod y = -1 AND sum y purely
     imaginary; among the five product-(-1) triples exactly the
     two of the form (antipodal pair) + (order-4 point) qualify —
     one Galois orbit: {1,5,6} and sigma_3 of it, {2,3,7}.
  3. J_4 = 13 = 5 + 8: real fiber untouched -> prod y = -1, i.e.
     3-subsets of Z_8 minus 0 summing to 4 (five, listed); real
     fiber used -> the unit equation 2(1 + prod y) = prod(1 - y),
     with eight solutions in three Galois orbits (4 + 2 + 2),
     every solution containing an antipodal pair (the level-8
     fold/balance signature).

With the sharp cut bound (thm:cube-dichotomy) these derived
constants close the first rung of the tower induction.
"""
import cmath
import itertools
import math
import sys

sys.path.insert(0, __import__('os').path.join(
    __import__('os').path.dirname(__import__('os').path.abspath(
        __file__)), ".."))
import vanish  # noqa: E402

P = 2130706433

FIVE = [{1, 4, 7}, {1, 5, 6}, {2, 3, 7}, {2, 4, 6}, {3, 4, 5}]
EIGHT_ORBITS = [
    [{1, 2, 3, 7}, {1, 3, 5, 6}, {1, 5, 6, 7}, {2, 3, 5, 7}],
    [{1, 2, 5, 6}, {2, 3, 6, 7}],
    [{1, 4, 5, 6}, {2, 3, 4, 7}],
]
J3 = [{1, 5, 6}, {2, 3, 7}]


def semantic_joint():
    vs = vanish.VsSpace(P, 16, 7)
    D16 = vs.domain()
    w = [(pow(x, 7, P) + pow(x, 15, P)) % P for x in D16]
    w[0] = (w[0] - 4) % P
    w[8] = (w[8] + 4) % P
    per = {}
    for sub in itertools.combinations(range(16), 8):
        xs = [D16[j] for j in sub]
        c7 = 0
        for j in range(8):
            d = 1
            for j2 in range(8):
                if j2 != j:
                    d = d * ((xs[j] - xs[j2]) % P) % P
            c7 = (c7 + w[sub[j]] * pow(d, P - 2, P)) % P
        infib = tuple(j for j in range(8)
                      if j in sub and j + 8 in sub)
        halffib = tuple(j for j in range(8)
                        if (j in sub) != (j + 8 in sub))
        out = frozenset(range(8)) - set(infib) - set(halffib)
        per.setdefault((len(out), out), []).append(c7 == 0)
    joint = {}
    for (F, out), fires in per.items():
        if all(fires):
            joint.setdefault(F, set()).add(out)
    return joint


def main():
    joint = semantic_joint()
    ok1 = set(joint.keys()) == {3, 4} and len(joint[3]) == 2 \
        and len(joint[4]) == 13

    # equations reproduce semantics
    Z8 = [cmath.exp(2j * math.pi * k / 8) for k in range(8)]
    eq4 = set()
    for D in itertools.combinations(range(8), 4):
        ys = [Z8[k] for k in D]
        prod = 1
        for y in ys:
            prod *= y
        if 0 in D:
            if abs(prod + 1) < 1e-9:
                eq4.add(frozenset(D))
        else:
            rhs = 1
            for y in ys:
                rhs *= (1 - y)
            if abs(2 * (1 + prod) - rhs) < 1e-9:
                eq4.add(frozenset(D))
    eq3 = set()
    for D in itertools.combinations(range(8), 3):
        ys = [Z8[k] for k in D]
        prod = ys[0] * ys[1] * ys[2]
        tr = sum(ys)
        if abs(prod + 1) < 1e-9 and abs(tr.real) < 1e-9:
            eq3.add(frozenset(D))
    ok2 = eq4 == joint[4] and eq3 == joint[3]

    # closed-form decompositions
    with1 = {frozenset({0} | s) for s in FIVE}
    sums_ok = all(sum(s) % 8 == 4 for s in FIVE)
    without1 = {frozenset(s) for orb in EIGHT_ORBITS for s in orb}
    pair_law = all(any((a + 4) % 8 in s for a in s)
                   for s in without1)
    galois = all(
        {frozenset((3 * k) % 8 for k in s) for s in
         (set(x) for x in orb)} <= {frozenset(x) for x in orb}
        for orb in EIGHT_ORBITS)
    ok3 = (with1 | without1) == joint[4] and sums_ok and pair_law \
        and len(with1) == 5 and len(without1) == 8 and galois
    ok4 = {frozenset(s) for s in J3} == joint[3] and \
        frozenset((3 * k) % 8 for k in J3[0]) == frozenset(J3[1])

    checks = [
        (f"semantic joint sets: J_3 = {len(joint[3])}, J_4 = "
         f"{len(joint[4])}, J_F = 0 for F <= 2", ok1),
        ("derived equations reproduce semantics exactly (J_4: "
         "prod = -1 / unit equation; J_3: prod = -1 and imaginary "
         "trace)", ok2),
        ("J_4 = 5 + 8 in closed form: five sum-4 triples with the "
         "real fiber + eight unit-equation solutions in Galois "
         "orbits 4+2+2, each containing an antipodal pair", ok3),
        ("J_3 = 2: antipodal pair + order-4 point, one Galois "
         "orbit", ok4),
    ]
    fails = 0
    for name, okc in checks:
        print(f"[{'PASS' if okc else 'FAIL'}] {name}")
        fails += not okc
    print("ALL PASS" if not fails else f"{fails} FAILURES")
    return fails


if __name__ == "__main__":
    sys.exit(main())
