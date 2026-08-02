"""Stage 61 — the F=7 stratum of the sign-flip at (32,16) derived:
the special shell at the danger strata is a torsion-ratio census
(notes sec:induction-draft, 'The F=7 layer').

With odd syndrome slices vanishing, the h=2 section form is EVEN:
P(eps) = phi_0(D') + phi_2(D') (eps_1 x_1)(eps_2 x_2). A non-joint
configuration fires exactly 2 sections iff the half-fiber pair
resonates with the torsion ratio t(D') = phi_0/phi_2 (pair
exponent sum in t's class mod 16); t outside mu_32 contributes 0.

Census (pinned): 10 joint D' (= J_7), 6,006 resonant D' with
12,882 resonant pairs; Z^(7) = 4*10*36 + 2*12,882 = 27,204 = the
carded stage-45 measured value (gated); per-configuration law
validated semantically on 30 random D'. With shell (21,000, fold
formula) and members (2,952, tier law) exact, Delta_7 = 3,252 is
derived. CORRECTED BOOKKEEPING from stage 60: at F=8 the
unit-equation count 94 = 90 member corrections + Delta_8 = 4 (the
full beyond-shell layer, not Delta alone).
"""
import itertools
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), ".."))
import vanish  # noqa: E402

P = 2130706433
dom = vanish.subgroup(P, 32)
w = [(pow(x, 15, P) + pow(x, 31, P)) % P for x in dom]
w[0] = (w[0] - 4) % P
w[16] = (w[16] + 4) % P
Y = [pow(dom[1], 2 * j, P) % P for j in range(16)]
DLOG = {dom[a]: a for a in range(32)}


def phis(D):
    e = [1] + [0] * 7
    for j in D:
        for m in range(7, 0, -1):
            e[m] = (e[m] + Y[j] * e[m - 1]) % P
    p0 = (3 + e[1] - e[2] + e[3] - e[4] + e[5] - e[6] + e[7]) % P
    p2 = (-1 + e[1] - e[2] + e[3] - e[4] + e[5] - e[6]
          - 3 * e[7]) % P
    return p0, p2


def dd_fires(nodes_idx):
    xs = [dom[i] for i in nodes_idx]
    dens = []
    for i in range(16):
        d = 1
        for j in range(16):
            if j != i:
                d = d * ((xs[i] - xs[j]) % P) % P
        dens.append(d)
    pref = [1] * 17
    for i in range(16):
        pref[i + 1] = pref[i] * dens[i] % P
    inv_all = pow(pref[16], P - 2, P)
    invs = [0] * 16
    for i in range(15, -1, -1):
        invs[i] = inv_all * pref[i] % P
        inv_all = inv_all * dens[i] % P
    c = 0
    for i in range(16):
        c = (c + w[nodes_idx[i]] * invs[i]) % P
    return c == 0


def main():
    joint = res_D = res_pairs = 0
    for D in itertools.combinations(range(16), 7):
        p0, p2 = phis(D)
        if p0 == 0 and p2 == 0:
            joint += 1
            continue
        if p2 == 0:
            continue
        t = p0 * pow(p2, P - 2, P) % P
        if pow(t, 32, P) != 1:
            continue
        a = DLOG[t] % 16
        rest = [f for f in range(16) if f not in D]
        n = sum(1 for h1, h2 in itertools.combinations(rest, 2)
                if (h1 + h2) % 16 == a)
        if n:
            res_D += 1
            res_pairs += n
    zpred = 4 * joint * 36 + 2 * res_pairs

    HERE = os.path.dirname(os.path.abspath(__file__))
    meas = json.load(open(os.path.join(
        HERE, '..', 'data', 'record-words-s32',
        'sf32_strata.json')))['Z_r']
    ok1 = joint == 10 and res_D == 6006 and res_pairs == 12882
    ok2 = zpred == 27204 == meas[7]

    rng = random.Random(61)
    allD = list(itertools.combinations(range(16), 7))
    ok3 = True
    for _ in range(30):
        D = rng.choice(allD)
        p0, p2 = phis(D)
        if p0 == 0 and p2 == 0:
            continue
        rest = [f for f in range(16) if f not in D]
        a = None
        if p2 != 0:
            t = p0 * pow(p2, P - 2, P) % P
            if pow(t, 32, P) == 1:
                a = DLOG[t] % 16
        sem = pred = 0
        for H in itertools.combinations(rest, 2):
            I = [f for f in rest if f not in H]
            for s1 in (0, 1):
                for s2 in (0, 1):
                    nodes = [q for f in I for q in (f, f + 16)]
                    nodes += [H[0] + 16 * s1, H[1] + 16 * s2]
                    sem += dd_fires(nodes)
            if a is not None and (H[0] + H[1]) % 16 == a:
                pred += 2
        ok3 &= (sem == pred)

    checks = [
        (f"torsion-ratio census: {joint} joint, {res_D:,} resonant "
         f"D' with {res_pairs:,} resonant pairs", ok1),
        (f"Z^(7) = 4*10*36 + 2*{res_pairs:,} = {zpred:,} = carded "
         "measured value; Delta_7 = 3,252 derived", ok2),
        ("per-configuration even-form pair law validated "
         "semantically (30 random D')", ok3),
    ]
    fails = 0
    for name, okc in checks:
        print(f"[{'PASS' if okc else 'FAIL'}] {name}")
        fails += not okc
    print("ALL PASS" if not fails else f"{fails} FAILURES")
    return fails


if __name__ == "__main__":
    sys.exit(main())
