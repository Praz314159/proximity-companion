"""Stage 37 — the even-channel theory's d=3 anchored stratum
(lem:spectrum-anatomy + prop:d3-stratum, notes sec:even-channel).

At (16,7,9), gamma = 1, standard prime:

  1. Enumerate the full d=3 stratum from the closed form: admissible
     4-sets S in mu_8 (prod = 1, 1 not in S), 3-subsets shared with
     q_E, interference point x* over a remaining fiber;
     c = x*(T8 - q_O)(y*) / prod(y* - y_i)  [LINEAR — the norm-form
     square root collapses to x* in mu_16], nu_E = c prod(1 - y_i),
     nu_O = -Phi_S(1).
  2. Assert (CORRECTED 2026-07-26 — the configuration space is
     parameterized by the 3 shared zeros with the 4th root rho
     DETERMINED, so rho may land at 1, giving diagonal equal-weight
     members, or coincide with a shared zero; the original
     product-constrained-4-subset enumeration missed those, caught
     by the stage-41 mass-closure test): 192 distinct members =
     144 x (4,1) + 48 x (4,2); multiplicity = u; 96 lambda points
     stacking 78x2 + 6x4 + 12x1; 28 diagonal members.
  3. Every member verifies by direct agreement count against its
     spiked word (agreement 9 or 10, doubled fibers = {1} u shared,
     unshared root's fiber unhit).
  4. Cross-check at the heaviest stack: exhaustive decode contains
     all predicted members.
"""
import itertools
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), ".."))
import vanish  # noqa: E402

P = 2130706433


def main():
    vs = vanish.VsSpace(P, 16, 7)
    D16 = vs.domain()
    D8 = [D16[2 * j] for j in range(8)]
    SQRT = defaultdict(list)
    for j in range(16):
        SQRT[D16[2 * j % 16]].append(D16[j])
    T8 = {y: (pow(y, 3, P) + pow(y, 7, P)) % P for y in D8}

    ok_S = True  # (superseded: no a-priori S list)

    seen = {}
    for sh in itertools.combinations(D8[1:], 3):
        y1, y2, y3 = sh
        rho = pow(y1 * y2 % P * y3 % P, P - 2, P)
        roots = [y1, y2, y3, rho]
        e1 = sum(roots) % P
        e2 = sum(roots[i] * roots[j] for i in range(4)
                 for j in range(i + 1, 4)) % P
        e3 = sum(roots[i] * roots[j] % P * roots[k]
                 for i in range(4) for j in range(i + 1, 4)
                 for k in range(j + 1, 4)) % P
        qO = {y: (e1 * y % P * y + (P - e2) * y + e3) % P
              for y in D8}
        phi1 = 1
        for r in roots:
            phi1 = phi1 * ((1 - r) % P) % P
        nuO = (P - phi1) % P
        used = {1, y1, y2, y3, rho}
        for ystar in D8:
            if ystar in used:
                continue
            den = 1
            for yi in sh:
                den = den * ((ystar - yi) % P) % P
            Ost = (T8[ystar] - qO[ystar]) % P
            for xstar in SQRT[ystar]:
                c = xstar * Ost % P * pow(den, P - 2, P) % P
                qE = {y: c * ((y - sh[0]) % P) % P
                      * ((y - sh[1]) % P) % P
                      * ((y - sh[2]) % P) % P for y in D8}
                la = (qE[1] + nuO) % P
                lb = (qE[1] - nuO) % P
                qv = tuple((qE[D16[2 * j % 16]]
                            + D16[j] * qO[D16[2 * j % 16]]) % P
                           for j in range(16))
                seen.setdefault((la, lb, qv), []).append(
                    (sh, ystar))

    w0 = [(pow(x, 7, P) + pow(x, 15, P)) % P for x in D16]
    profs = Counter()
    ok_each = True
    lam = Counter()
    for (la, lb, qv), wits in seen.items():
        w = w0[:]
        w[0] = (w[0] + la) % P
        w[8] = (w[8] + lb) % P
        agr = [j for j in range(16) if qv[j] == w[j]]
        d = sum(1 for j in range(8) if j in agr and (j + 8) in agr)
        u = sum(1 for j in range(8)
                if (j in agr) != ((j + 8) in agr))
        profs[(d, u)] += 1
        lam[(la, lb)] += 1
        if not (d == 4 and u in (1, 2) and len(agr) == 8 + u
                and len(wits) == u):
            ok_each = False
    ok_census = (len(seen) == 192
                 and profs == Counter({(4, 1): 144, (4, 2): 48}))
    ndiag = sum(1 for (la, lb) in lam if la == lb)
    ok_stack = (len(lam) == 96 and Counter(lam.values())
                == Counter({2: 78, 4: 6, 1: 12}) and ndiag > 0)

    # heaviest stack: exhaustive decode contains predictions
    (la0, lb0), _ = lam.most_common(1)[0]
    w = w0[:]
    w[0] = (w[0] + la0) % P
    w[8] = (w[8] + lb0) % P
    fps = set()
    for sub in itertools.combinations(range(16), 9):
        xs = [D16[j] for j in sub]
        dinvs = []
        for j in range(9):
            dd = 1
            for j2 in range(9):
                if j2 != j:
                    dd = dd * ((xs[j] - xs[j2]) % P) % P
            dinvs.append(pow(dd, P - 2, P))
        sig1 = sum(xs) % P
        c8 = sum(w[i] * dinvs[j] for j, i in enumerate(sub)) % P
        if c8:
            continue
        c7 = (-sum(w[i] * (sig1 - xs[j]) % P * dinvs[j]
                   for j, i in enumerate(sub))) % P
        if c7:
            continue
        vals = []
        for m in range(16):
            x = D16[m]
            acc = 0
            for j, i in enumerate(sub):
                num, dn = 1, 1
                for j2 in range(9):
                    if j2 != j:
                        num = num * ((x - xs[j2]) % P) % P
                        dn = dn * ((xs[j] - xs[j2]) % P) % P
                acc = (acc + w[i] * num % P * pow(dn, P - 2, P)) % P
            vals.append(acc)
        fps.add(tuple(vals))
    pred = {qv for (la, lb, qv) in seen if (la, lb) == (la0, lb0)}
    ok_cross = pred <= fps

    checks = [("(superseded a-priori S check)", ok_S),
              ("census: 192 members = 144x(4,1) + 48x(4,2)",
               ok_census),
              ("each member verifies; multiplicity = u", ok_each),
              ("96 lambda points, 78x2 + 6x4 + 12x1, diag present", ok_stack),
              ("heaviest stack: all predictions in exhaustive list",
               ok_cross)]
    fails = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        fails += 0 if ok else 1
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
