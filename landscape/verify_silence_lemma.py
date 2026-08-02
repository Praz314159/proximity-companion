"""Stage 58 — the silence lemma, proven and audited
(lem:silence, notes sec:torsion-toolkit).

The lemma (proven by the sigma_17-cocycle argument): in any
fold-unit configuration, the unit decomposition has m_c = 0 at
every ODD canonical index, and the odd structure is forced:
  (i)  odd simple half-fibers occur in balanced pairs {c, 16-c}
       (2m_c = a_c - b_c with a, b in {0,1}: integrality);
  (ii) a doubled element at an odd fiber is never alone (sigma
       forces 2m_c = 2 - b_c i.e. m_c = 1, unrealizable by the
       even-coefficient section variable 2x) and, when antipode-
       accompanied, must have the antipodal half IN S
       (2m_c = 1 - b_c: integrality forces b_c = 1, m_c = 0).

Audit against both derivations:
  1. Shell-1250 pipeline: every integrality survivor (1,257
     configs) is odd-balanced.
  2. (b)-map case B, odd doubled fiber: dblalone contributes 0;
     dblanti contributes 2,896, every contributor with 16-fd in S;
     even-fd 3,060 + odd-fd 2,896 = 5,956 (the stage-57 total).
"""
import sys as _s, os as _o
_s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..', 'empirics'))
from analysis.toolkit import negamul as _tk_negamul  # noqa: E402
import itertools
import math
import cmath
import sys

import numpy as np

HALF = 16
MS = [1, 3, 5, 7, 9, 11, 13, 15]
FIBERS = list(range(1, 16))


def negamul(u, v):
    return _tk_negamul(u, v, HALF)


def one_minus(e):
    c = [0] * HALF
    c[0] = 1
    if e < HALF:
        c[e] -= 1
    else:
        c[e - HALF] += 1
    return c


def exact_is(exps, target):
    acc = [1] + [0] * (HALF - 1)
    for e in exps:
        acc = negamul(acc, one_minus(e % 32))
    return acc[0] == target and all(x == 0 for x in acc[1:])


def logvec(e):
    return np.array([math.log(abs(1 - cmath.exp(2j*math.pi*m*e/32)))
                     for m in MS])


L1 = {e: logvec(e) for e in range(1, 32) if e != 16}
L1[16] = np.full(8, math.log(2.0))


def val(e):
    order = 32 // math.gcd(e, 32)
    return 16 // (1 << (order.bit_length() - 2))


V = {e: val(e) for e in range(1, 32) if e != 16}
V[16] = 16
LU = {e: L1[(e + 16) % 32] - L1[e] for e in range(1, 16)}
M7 = np.stack([LU[e] for e in range(1, 8)], axis=1)
PINV = np.linalg.pinv(M7)


def solve_m(logC):
    m = PINV @ logC
    if np.linalg.norm(M7 @ m - logC) > 1e-8:
        return None
    mi = np.rint(m)
    if np.max(np.abs(m - mi)) > 1e-6:
        return None
    return mi.astype(int)


def canon(f):
    if f == 8:
        return None, 0
    return (f, 1) if f <= 7 else (16 - f, -1)


def audit_balance():
    n, bal = 0, True
    for p in range(1, 9):
        for P in itertools.combinations(FIBERS, p):
            vP = sum(V[(2 * q) % 32] for q in P)
            if vP > 32:
                continue
            rest = [f for f in FIBERS if f not in P]
            for S in itertools.combinations(rest, 16 - 2 * p):
                if vP + sum(V[e] for e in S) != 32:
                    continue
                if (sum(S) + 2 * sum(P)) % 16 != 0:
                    continue
                logC = np.full(8, math.log(4.0))
                for q in P:
                    logC -= L1[(2 * q) % 32]
                for e in S:
                    logC -= L1[e]
                if solve_m(logC) is None:
                    continue
                n += 1
                Ss = set(S)
                bal &= all((c in Ss) == ((16 - c) in Ss)
                           for c in (1, 3, 5, 7))
    return n, bal


def caseb_count(fd, kind):
    used = 2 if kind == 'dblalone' else 3
    vd = 2 * V[fd] if kind == 'dblalone' else \
        V[fd] + V[(2 * fd) % 32]
    rest0 = [f for f in FIBERS if f != fd]
    total, anti_ok = 0, True
    for p in range(0, 8):
        s = 16 - used - 2 * p
        if s < 0 or s > len(rest0):
            continue
        for P in itertools.combinations(rest0, p):
            vP = vd + sum(V[(2 * q) % 32] for q in P)
            if vP > 32:
                continue
            rest = [f for f in rest0 if f not in P]
            for S in itertools.combinations(rest, s):
                if vP + sum(V[e] for e in S) != 32:
                    continue
                if kind == 'dblalone':
                    base = 2 * fd + sum(2*q+16 for q in P) + sum(S)
                else:
                    base = 3*fd + 16 + sum(2*q+16 for q in P) + sum(S)
                if base % 16 != 0:
                    continue
                sum_par = ((-base // 16) % 2 + 2) % 2
                atoms = [(fd, kind)] + [(e, 'half') for e in S]
                logC = np.full(8, math.log(4.0))
                if kind == 'dblalone':
                    logC -= 2 * L1[fd]
                else:
                    logC -= L1[fd] + L1[(2 * fd) % 32]
                for q in P:
                    logC -= L1[(2 * q) % 32]
                for e in S:
                    logC -= L1[e]
                mi = solve_m(logC)
                if mi is None:
                    continue
                groups, freebits = {}, []
                for vid, (f, k2) in enumerate(atoms):
                    cidx, sgn = canon(f)
                    co = (2 if k2 == 'dblalone' else 1) * sgn
                    pw = 0 if k2 == 'dblalone' else 1
                    if cidx is None:
                        freebits.append((vid, pw))
                    else:
                        groups.setdefault(cidx, []).append(
                            (vid, co, pw))
                ok = all(c in groups or mi[c - 1] == 0
                         for c in range(1, 8))
                options = []
                if ok:
                    for c, vs in groups.items():
                        good = [bits for bits in range(1 << len(vs))
                                if sum(co * ((bits >> i) & 1)
                                       for i, (v2, co, pw)
                                       in enumerate(vs))
                                == mi[c - 1]]
                        if not good:
                            ok = False
                            break
                        options.append([(b, vs) for b in good])
                if not ok:
                    continue
                cnt = 0
                for combo in itertools.product(*options) \
                        if options else [()]:
                    xass = {}
                    for (bits, vs) in combo:
                        for i, (vid, co, pw) in enumerate(vs):
                            xass[vid] = (bits >> i) & 1
                    for fb in range(1 << len(freebits)):
                        for i, (vid, pw) in enumerate(freebits):
                            xass[vid] = (fb >> i) & 1
                        par = sum(xass.get(vid, 0)
                                  for vid, (f, k2)
                                  in enumerate(atoms)
                                  if k2 != 'dblalone')
                        if par % 2 != sum_par:
                            continue
                        exps = [(2 * q) % 32 for q in P]
                        for vid, (f, k2) in enumerate(atoms):
                            side = 16 * xass.get(vid, 0)
                            if k2 == 'half':
                                exps.append(f + side)
                            elif k2 == 'dblalone':
                                exps += [f + side, f + side]
                            else:
                                exps += [f + side, f + side,
                                         f + 16 - side]
                        if exact_is(exps, 4):
                            cnt += 1
                if cnt:
                    total += cnt
                    if fd % 2 == 1 and kind == 'dblanti':
                        anti_ok &= (16 - fd) in S
    return total, anti_ok


def main():
    n, bal = audit_balance()
    ok1 = n == 1257 and bal

    odd_alone = sum(caseb_count(fd, 'dblalone')[0]
                    for fd in (1, 3, 5, 7, 9, 11, 13, 15))
    odd_anti, anti_law = 0, True
    for fd in (1, 3, 5, 7, 9, 11, 13, 15):
        c, a = caseb_count(fd, 'dblanti')
        odd_anti += c
        anti_law &= a
    even_total = sum(caseb_count(fd, k)[0]
                     for fd in (2, 4, 6, 8, 10, 12, 14)
                     for k in ('dblalone', 'dblanti'))
    ok2 = odd_alone == 0
    ok3 = odd_anti == 2896 and anti_law
    ok4 = even_total + odd_anti == 5956

    checks = [
        (f"balance law: all {n} integrality survivors of the "
         "shell-1250 pipeline are odd-balanced", ok1),
        ("odd doubled-alone contributes 0 (proven impossible: "
         "sigma forces m = 1, unrealizable by coefficient 2x)",
         ok2),
        (f"odd doubled-with-antipode contributes {odd_anti:,}, "
         "every contributor with the antipodal half in S "
         "(forced: b = 1)", ok3),
        (f"case-B total consistency: {even_total:,} (even fd) + "
         f"{odd_anti:,} (odd fd) = 5,956", ok4),
    ]
    fails = 0
    for name, okc in checks:
        print(f"[{'PASS' if okc else 'FAIL'}] {name}")
        fails += not okc
    print("ALL PASS" if not fails else f"{fails} FAILURES")
    return fails


if __name__ == "__main__":
    sys.exit(main())
