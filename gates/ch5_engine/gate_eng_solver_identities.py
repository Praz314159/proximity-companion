#!/usr/bin/env python3
r"""Gate: the solver's identity layer (streamlined notes v2, ch. 5
sec 5.2): standardization and the class (eng:standard), the budget's
norm facts (eng:budget), and the argument functional (eng:argument),
each exercised as an exact identity in Z[zeta].

  S1 (eng:standard, first display): for random members E at s = 16, 32,
     prod (1-d) * prod_{x_e=1} (1-zeta^e) == refprod(skel) *
     prod_{x_e=1} (1+zeta^e), exact in Cyclo -- the integral form of
     the standardization.
  S2 (eng:standard, second display): sum of exponents of E ==
     T(skel) + (s/2)(|P| + [-1 in E] + sum x) mod s -- the class
     reading.
  S3 (eng:budget): |Nm(1 - zeta^j)| = 2^{nu_j} for every atom, and
     |Nm(1 + zeta^e)| = |Nm(1 - zeta^e)| so every fold unit has unit
     norm; at s = 16..64 via Cyclo.norm_i128.
  S4 (eng:argument): random nonnegative combinations of the three
     calibrating identities (fold pair, cascade pairing, reflection)
     give balanced exponent vectors Delta; the functional's predicted
     zeta^theta is verified EXACTLY in Cyclo:
     prod_{Delta_j > 0} atoms == zeta^theta * prod_{Delta_j < 0} atoms.
  M (mutation): a corrupted theta fails the S4 ring identity; an
     unbalanced Delta is rejected by the functional's parity screen.

No floats anywhere. Hardened standard.
"""

GATE = {
    "labels": ["eng:standard", "eng:budget", "eng:argument", "eng:linear"],
    "notes": "v2 ch.5 sec 5.2 (The Solver -- identity layer)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": ["vanish.Cyclo"],
    "supersedes": [],
    "regenerate": "python3 gates/ch5_engine/gate_eng_solver_identities.py",
}

import math
import random
import sys
from collections import Counter

import vanish

random.seed(52)
C = vanish.Cyclo


def cyclo_int(s, n):
    out = C.monomial(s, 0)
    return C([n * c for c in out.coeffs()])


def prod_terms(s, terms):
    """Product of Cyclo terms; terms = list of Cyclo."""
    out = C.monomial(s, 0)
    for t in terms:
        out = out.mul(t)
    return out


def one_plus(s, e):
    return C.monomial(s, 0).add(C.monomial(s, e % s))


def skeleton_of(s, E):
    es, half = set(E), s // 2
    P_, H_, sides = [], [], {}
    for e in range(1, half):
        lo, hi = e in es, (e + half) in es
        if lo and hi:
            P_.append(e)
        elif lo or hi:
            H_.append(e)
            sides[e] = int(hi)
    return P_, H_, int(half in es), sides


def check_standard(s, trials):
    for _ in range(trials):
        m = random.randrange(1, s)
        E = random.sample([e for e in range(1, s)], m)
        P_, H_, sp, sides = skeleton_of(s, E)
        ones = [e for e in H_ if sides[e] == 1]
        # S1: integral standardization
        lhs = C.prod_one_minus(s, E).mul(C.prod_one_minus(s, ones))
        ref = C.prod_one_minus(s, [(2 * e) % s for e in P_]).mul(
            C.prod_one_minus(s, H_))
        ref = ref.mul(cyclo_int(s, 2 ** sp))
        rhs = ref.mul(prod_terms(s, [one_plus(s, e) for e in ones]))
        assert lhs == rhs, f"S1 STANDARDIZATION s={s} E={sorted(E)}"
        # S2: the class reading
        T = (2 * sum(P_) + sum(H_)) % s
        xs = sum(sides.values())
        lhs_exp = sum(E) % s
        rhs_exp = (T + (s // 2) * (len(P_) + sp + xs)) % s
        assert lhs_exp == rhs_exp, f"S2 CLASS s={s} E={sorted(E)}"
    print(f"  S1+S2: standardization + class reading exact on {trials} "
          f"random members at s={s}")


def check_budget(s):
    n_atoms = 0
    for j in range(1, s):
        nu = math.gcd(j, s)
        nm = abs(C.one_minus(s, j).norm_i128())
        assert nm == 2 ** nu, f"S3 ATOM NORM s={s} j={j}: {nm}"
        n_atoms += 1
        if j < s // 2 and j != s // 4:
            nm_plus = abs(one_plus(s, j).norm_i128())
            assert nm_plus == nm, f"S3 UNIT NORM s={s} e={j}"
    assert n_atoms == s - 1, f"work counter: S3 atoms s={s}"
    print(f"  S3: |Nm(atom_j)| = 2^nu_j all j, fold units unit-norm, s={s}")


def theta_formula(s, delta):
    rhs = (sum(j * c for j, c in delta.items())
           - (s // 2) * sum(delta.values())) % (2 * s)
    assert rhs % 2 == 0, "argument parity"
    return (rhs // 2) % s


def check_argument(s, trials):
    # instance generators: (Delta, theta) with prod atoms^Delta = zeta^theta
    def fold_pair():
        e = random.randrange(1, s // 2)
        return Counter({e: 1, e + s // 2: 1, (2 * e) % s: -1}), 0
    def pairing():
        j = random.randrange(1, s // 2, 2)
        return Counter({j: 1, s // 2 - j: 1, (2 * j) % s: -1}), (s - j) % s
    def reflection():
        j = random.randrange(1, s, 2)
        return Counter({(s - j) % s: 1, j: -1}), (s // 2 - j) % s
    gens = [fold_pair, pairing, reflection]
    n_run = 0
    for _ in range(trials):
        delta, theta = Counter(), 0
        for _ in range(random.randrange(1, 5)):
            d, t = random.choice(gens)()
            c = random.randrange(1, 3)
            for j, v in d.items():
                delta[j] += c * v
            theta = (theta + c * t) % s
        delta = Counter({j: v for j, v in delta.items() if v and j % s})
        if not delta:
            continue
        n_run += 1
        # the formula must reproduce the composed theta
        assert theta_formula(s, delta) == theta, f"S4 FORMULA s={s} {delta}"
        # and the ring must agree exactly: num == zeta^theta * den
        num = prod_terms(s, [C.one_minus(s, j) for j, v in delta.items()
                             for _ in range(max(v, 0))])
        den = prod_terms(s, [C.one_minus(s, j) for j, v in delta.items()
                             for _ in range(max(-v, 0))])
        assert num == C.monomial(s, theta).mul(den), f"S4 RING s={s} {delta}"
    assert n_run >= trials * 3 // 4, \
        f"work counter: S4 nonempty combinations s={s} ({n_run})"
    print(f"  S4: argument functional exact (formula + ring) on {n_run} "
          f"random balanced combinations at s={s}")


def main():
    for s in (16, 32):
        check_standard(s, 200)
        check_budget(s)
        check_argument(s, 200)
    check_budget(64)

    # M: mutation controls
    s = 16
    # pairing instance at j=3: (1-z^3)(1-z^5) = z^13 (1-z^6), theta = 13
    num = C.one_minus(s, 3).mul(C.one_minus(s, 5))
    den = C.one_minus(s, 6)
    assert num == C.monomial(s, 13).mul(den), "M sanity: true theta holds"
    assert num != C.monomial(s, 14).mul(den), \
        "M: corrupted theta passes the S4 ring identity"
    try:
        theta_formula(s, Counter({3: 1, 5: 1, 7: -1}))   # unbalanced Delta
        parity_caught = False
    except AssertionError:
        parity_caught = True
    assert parity_caught, \
        "M: unbalanced Delta passes the argument parity screen"
    print("  M: mutation controls live (corrupted theta fails the ring; "
          "unbalanced Delta fails the parity screen)")
    print("gate_eng_solver_identities: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
