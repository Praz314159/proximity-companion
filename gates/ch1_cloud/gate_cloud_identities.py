#!/usr/bin/env python3
r"""Gate: the moment cloud's identity layer (streamlined notes v2,
ch. 1): the fold, the two unit identities, valuations, conservation,
two-power rigidity, the structural dichotomy, and the silence lemma.

  I1 (cloud:fold)        (1-z^e)(1-z^{e+s/2}) = 1-z^{2e}, exact in
                         Z[zeta], all e, s = 16..64;
  I2 (cloud:identities)  u_e u_{s/2-e} = -1 and u_{s/4} = zeta^{s/4},
                         in the integral forms, exact;
  I3 (cloud:valuation)   |Nm(1 - zeta^e)| = 2^{gcd(e,s)};
  I4 (cloud:conservation) for random subsets E, |Nm(prod (1-zeta^e))|
                         = 2^{sum s/ord} -- the conservation law read
                         through the norm;
  I5 (cloud:rigidity)    a vector a has sum a_e zeta^e = 0 iff it is
                         an integer combination of the antipodal
                         relations (checked as the equivalence
                         a_e = a_{e+s/2} on random vanishing and
                         non-vanishing sums, via Cyclo reduction);
  I6 (cloud:structural)  equal ring values reduce equally at every
                         prime; distinct ring values collide mod p
                         only when p | Nm(difference) -- both
                         directions exercised on random pairs, with a
                         camera at a split prime;
  I7 (cloud:silence)     on the COMPLETE fiber of the rational target
                         4 at s = 16 (exhaustive over all subsets of
                         mu_s \ {1}): every member's odd half slots
                         occur in balanced complementary pairs.
  M  (mutation)          a corrupted coefficient of an atom breaks the
                         I3 valuation; a broken antipodal symmetry no
                         longer vanishes (I5); a wrong fold partner
                         breaks I1. Hardened standard (work counters
                         on the sampled branches, exact fiber pin).
"""

GATE = {
    "labels": ["cloud:fold", "cloud:identities", "cloud:valuation",
               "cloud:conservation", "cloud:rigidity",
               "cloud:structural", "cloud:silence"],
    "notes": "v2 ch.1 (the moment cloud -- identity layer)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish.Cyclo"],
    "supersedes": [],
    "regenerate": "python3 gates/ch1_cloud/gate_cloud_identities.py",
}

import math
import random
import sys
from itertools import combinations

import vanish

random.seed(19)
C = vanish.Cyclo


def one_plus(s, e):
    return C.monomial(s, 0).add(C.monomial(s, e % s))


def ring_sum(s, a):
    """sum_e a_e zeta^e as a Cyclo element (I5/M helper)."""
    val = C([0] * (s // 2))
    for e, ae in enumerate(a):
        if ae:
            m = C.monomial(s, e)
            val = val.add(C([ae * c for c in m.coeffs()]))
    return val


def ev_atoms(p, z, E):
    """prod (1 - z^e) mod p (I6 camera helper)."""
    x = 1
    for e in E:
        x = x * (1 - pow(z, e, p)) % p
    return x


def main():
    # I1 the fold
    for s in (16, 32, 64):
        for e in range(1, s):
            lhs = C.one_minus(s, e).mul(C.one_minus(s, (e + s // 2) % s))
            assert lhs == C.one_minus(s, (2 * e) % s), f"I1 s={s} e={e}"
    print("  I1: the fold exact, s=16..64")

    # I2 the two identities (integral forms)
    for s in (16, 32, 64):
        for e in range(1, s // 2):
            if e == s // 4:
                lhs = one_plus(s, s // 4)
                rhs = C.monomial(s, s // 4).mul(C.one_minus(s, s // 4))
                assert lhs == rhs, f"I2 torsion s={s}"
                continue
            f = s // 2 - e
            lhs = one_plus(s, e).mul(one_plus(s, f))
            rhs = C.one_minus(s, e).mul(C.one_minus(s, f)).neg()
            assert lhs == rhs, f"I2 s={s} e={e}"
    print("  I2: u_e u_(s/2-e) = -1 and u_(s/4) = zeta^(s/4), exact")

    # I3 valuations via norms
    for s in (16, 32, 64):
        for e in range(1, s):
            nm = abs(C.one_minus(s, e).norm_i128())
            assert nm == 2 ** math.gcd(e, s), f"I3 s={s} e={e}"
    print("  I3: |Nm(atom)| = 2^gcd, s=16..64")

    # I4 conservation on random subsets
    for s in (16, 32):
        for _ in range(50):
            E = random.sample(range(1, s), random.randrange(1, s // 2))
            nm = abs(C.prod_one_minus(s, E).norm_i128())
            assert nm == 2 ** sum(math.gcd(e, s) for e in E), f"I4 s={s} E={E}"
    print("  I4: conservation law through the norm, 50 random subsets/level")

    # I5 rigidity: vanishing <=> antipodal decomposition
    for s in (16, 32):
        for _ in range(50):
            a = [random.randrange(-3, 4) for _ in range(s)]
            val = C([0] * (s // 2))
            for e, ae in enumerate(a):
                if ae:
                    m = C.monomial(s, e)
                    m = C([ae * c for c in m.coeffs()])
                    val = val.add(m)
            vanishes = val.is_zero()
            antipodal = all(a[e] == a[e + s // 2] for e in range(s // 2))
            assert vanishes == antipodal, f"I5 s={s}"
    # the random sample almost never lands on the vanishing branch --
    # force it: constructed antipodal vectors must vanish
    n_vanish = 0
    for s in (16, 32):
        for _ in range(25):
            a = [random.randrange(-3, 4) for _ in range(s // 2)] * 2
            assert ring_sum(s, a).is_zero(), f"I5 forced antipodal s={s}"
            n_vanish += 1
    assert n_vanish == 50, "work counter: I5 vanishing branch"
    print("  I5: vanishing sums = antipodal combinations, both directions "
          "(50 forced vanishing)")

    # I6 the structural dichotomy with a camera
    p = 65537
    n_dec = n_eq = 0
    for s in (16, 32):
        g = 3
        z = pow(g, (p - 1) // s, p)
        for _ in range(30):
            E1 = random.sample(range(1, s), s // 4)
            E2 = random.sample(range(1, s), s // 4)
            v1, v2 = C.prod_one_minus(s, E1), C.prod_one_minus(s, E2)
            diff = v1.sub(v2)
            def ev(E):
                x = 1
                for e in E:
                    x = x * (1 - pow(z, e, p)) % p
                return x
            if diff.is_zero():
                assert ev(E1) == ev(E2), "I6 equal values differ mod p"
                n_dec += 1
            else:
                nm = abs(diff.norm_i128())
                if nm % p != 0:
                    assert ev(E1) != ev(E2), "I6 collision without norm"
                    n_dec += 1
        # the random sample almost never produces equal values -- force
        # the equal branch with a reordered atom multiset
        E1 = random.sample(range(1, s), s // 4)
        E2 = list(E1)
        random.shuffle(E2)
        assert C.prod_one_minus(s, E1).sub(
            C.prod_one_minus(s, E2)).is_zero(), "I6 forced equal (ring)"
        assert ev_atoms(p, z, E1) == ev_atoms(p, z, E2), "I6 forced equal"
        n_eq += 1
    assert n_dec >= 40, f"work counter: I6 decided pairs ({n_dec})"
    assert n_eq == 2, "work counter: I6 equal branch"
    print("  I6: structural dichotomy at a split camera, 30 pairs/level "
          "+ forced equal pair/level")

    # I7 silence on the complete fiber of 4 at s = 16
    s = 16
    four = C([4] + [0] * (s // 2 - 1))
    n_fiber = 0
    for msk in range(1, 1 << (s - 1)):
        E = [e for e in range(1, s) if msk >> (e - 1) & 1]
        if C.prod_one_minus(s, E) == four:
            n_fiber += 1
            halves = [e for e in range(1, s // 2)
                      if (e in E) != ((e + s // 2) in E)]
            odd_canon = {}
            for e in halves:
                if e % 2 == 1:
                    c = min(e, s // 2 - e)
                    odd_canon[c] = odd_canon.get(c, 0) + 1
            assert all(v == 2 for v in odd_canon.values()), \
                f"I7 unbalanced odd halves E={E}"
    assert n_fiber > 0, "I7 empty fiber"
    assert n_fiber == 50, f"work counter: I7 fiber size ({n_fiber})"
    print(f"  I7: silence on the complete fiber of 4 at s=16 "
          f"({n_fiber} members, all odd halves balanced)")

    # M: mutation controls
    v = C.one_minus(16, 4)
    cs = list(v.coeffs())
    cs[0] += 1
    assert abs(C(cs).norm_i128()) != 2 ** math.gcd(4, 16), \
        "M: corrupted atom passes the I3 valuation"
    a = [random.randrange(-3, 4) for _ in range(8)] * 2
    a[0] += 1
    assert not ring_sum(16, a).is_zero(), \
        "M: broken antipodal symmetry still vanishes"
    lhs = C.one_minus(16, 3).mul(C.one_minus(16, (3 + 8 + 1) % 16))
    assert lhs != C.one_minus(16, 6), "M: wrong fold partner not caught"
    print("  M: mutation controls live (corrupted atom, broken antipodal "
          "symmetry, wrong fold partner all rejected)")
    print("gate_cloud_identities: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
