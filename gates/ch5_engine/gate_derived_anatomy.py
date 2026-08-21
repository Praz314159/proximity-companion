"""Gate: bit anatomy of the derived datum at (16,7,9).

The derived datum is a member content product times unit/marking
factors. Atoms are indexed by element exponents; the fold orbits
o_j = {+-j, +-(s/2 - j)} are closed under negation and +s/2, so a
full fiber (a pair {r, -r}) contributes 2 to its orbit — bit 0 —
while each single (a pair point, a half-fiber mark, a puncture)
contributes its orbit's half-indicator; unit and marking factors
are torsion and enter only the class residual. Verified exactly, at p = 65537 and p = 97, on
every level-one derived member S = fib(Y) u P (2240 members): for each odd orbit,
sum of exponent multiplicities mod 2 equals the half-indicator sum
h_j + h_{j'}, and the bits are invariant under side flips
(sign-independence). That is the split of eng:anatomy with residual
r_o = 0 for the content part.
"""

GATE = {
    "labels": ["eng:anatomy"],
    "notes": "bit anatomy of the derived datum at (16,7,9): odd-orbit "
             "exponent parity = half-indicator sum on every level-one "
             "member, invariant under side flips; eng:anatomy split with "
             "zero content residual",
    "status": "PROVEN+GATED",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": ["vanish.subgroup"],
    "supersedes": [],
    "regenerate": "python3 gates/ch5_engine/gate_derived_anatomy.py",
}

import itertools
import vanish

s = 16

# odd orbits at s = 16: o_j = {j, -j, 8-j, 8+j} mod 16, j in {1, 3}
ORB = {j: {j % 16, (-j) % 16, (8 - j) % 16, (8 + j) % 16} for j in (1, 3)}
for j, o in ORB.items():
    assert all(((-a) % 16 in o) and ((a + 8) % 16 in o) for a in o)


def run(p):
    dom = vanish.subgroup(p, s)
    dlog = {pow(dom[1], j, p): j for j in range(s)}
    half_dom = [x for x in dom if pow(x, 8, p) == 1]
    checked = flips = 0
    for Y in itertools.combinations(half_dom, 3):
            fib = [x for x in dom if pow(x, 2, p) in Y]
            avail = [x for x in dom if x not in fib]
            for P in itertools.combinations(avail, 2):
                    if P[0] == (p - P[1]) % p:
                            continue
                    S = fib + list(P)
                    exps = [dlog[x] for x in S]
                    # half-indicators: slots of the singles (squares of P), lower half
                    hslots = {dlog[pow(x, 2, p)] // 2 % 8 for x in P}
                    ok = True
                    for j, o in ORB.items():
                            b = sum(1 for e in exps if e in o) % 2
                            h = sum(1 for c in (j, 8 - j) if c in hslots) % 2
                            ok &= (b == h)
                    assert ok, f"anatomy split fails at Y={Y}, P={P}"
                    checked += 1
                    # sign-independence: flip each single's side (x -> -x)
                    for i in (0, 1):
                            Pf = list(P)
                            Pf[i] = (p - Pf[i]) % p
                            expf = [dlog[x] for x in fib + Pf]
                            for j, o in ORB.items():
                                    bf = sum(1 for e in expf if e in o) % 2
                                    b = sum(1 for e in exps if e in o) % 2
                                    assert bf == b, "sign dependence"
                            flips += 1
    assert checked == 2240, f"member count moved at p={p}: {checked}"
    print(f"p={p}: anatomy split and sign-independence verified on "
                f"{checked} members, {flips} side flips")
    return checked, flips


for p in (65537, 97):
    run(p)
print("GATE PASS: anatomy split (residual 0 on the content part) and "
      "sign-independence verified exhaustively at p = 65537 and p = 97; "
      "the derived datum has bit anatomy")
