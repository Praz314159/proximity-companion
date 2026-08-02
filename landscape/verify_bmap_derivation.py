"""Stage 57 — the (b)-map port: conj:special-shell's extremal
fiber at s=32 DERIVED from the fold-unit lattice (notes
sec:torsion-toolkit; the second full instance of the derivation
method after stage 56).

The (b)-near-member fiber of 4 (= M15 = 5,964, the stage-50
localization maximum) splits structurally: a kept S has rho = 1/
prod(S) either REAL (rho = -1: the equation becomes
prod_S (1-r) = 2 over 15-subsets with sum class 16 — the same
shape as the 1,250 problem) or DOUBLED (rho in S: the 16-multiset
T = S + {rho} has prod T = 1 exactly — the MULTISET SHELL with one
doubled point, value 4). Derived by the stage-56 pipeline with two
new atom types (doubled-alone: unit exponent 2x; doubled-with-
antipode): case A = 8, case B = 5,956 (= the measured 5,700 + 256
anatomy), total 5,964 — no shell enumeration anywhere.

THE SILENCE LAW EXTENDS: both cases have zero odd-unit support
(5 resp. 57 contributing exponent vectors, range extended to +-2
by the doubled elements). Three independent fiber problems now
obey odd-unit silence — the silence lemma is the next proof
target.
"""
import sys as _s, os as _o
_s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..', 'empirics'))
from analysis.toolkit import negamul as _tk_negamul  # noqa: E402
import sys
import itertools, math, cmath
import numpy as np

HALF = 16
MS = [1, 3, 5, 7, 9, 11, 13, 15]

def negamul(u, v):
    return _tk_negamul(u, v, HALF)

def one_minus(e):
    c = [0] * HALF; c[0] = 1
    if e < HALF: c[e] -= 1
    else: c[e - HALF] += 1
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

def canon(f):
    """(canonical index in 1..7 or None-for-8, sign)"""
    if f == 8: return None, 0
    return (f, 1) if f <= 7 else (16 - f, -1)

FIBERS = list(range(1, 16))
CONSTA = {}
CONSTB = {}

def case_a():
    """prod_S(1-r) = 2 over 15-subsets, sum = 16 mod 32."""
    total = 0
    for p in range(0, 8):
        s = 15 - 2 * p
        for P in itertools.combinations(FIBERS, p):
            vP = sum(V[(2 * q) % 32] for q in P)
            if vP > 16: continue
            rest = [f for f in FIBERS if f not in P]
            for S in itertools.combinations(rest, s):
                if vP + sum(V[e] for e in S) != 16: continue
                base = sum(2 * q + 16 for q in P) + sum(S)
                if base % 16 != 0: continue
                sum_par = ((16 - base) // 16) % 2
                atoms = [(e, 'half') for e in S]
                bexp = [x for q in P for x in (q, q + 16)]
                # base exponents for VALUE: pairs give (1-z^2q);
                # halves give (1-z^e) * u^x -> base value exps use
                # side-0; but exact check assembles real exps, so
                # for the LOG we need base = pairs(2q) + S(e)
                total += count_config_a(atoms, P, S, sum_par)
    return total

def count_config_a(atoms, P, S, sum_par):
    base_val_exps = [(2 * q) % 32 for q in P]
    logC = np.full(8, math.log(2.0))
    for e in base_val_exps: logC -= L1[e if e != 0 else 32]
    for e in S: logC -= L1[e]
    m = PINV @ logC
    if np.linalg.norm(M7 @ m - logC) > 1e-8: return 0
    mi = np.rint(m)
    if np.max(np.abs(m - mi)) > 1e-6: return 0
    mi = mi.astype(int)
    CONSTA.setdefault(tuple(mi), 0)
    groups, freebits = {}, []
    for vid, (f, kind) in enumerate(atoms):
        cidx, sgn = canon(f)
        if cidx is None: freebits.append(vid)
        else: groups.setdefault(cidx, []).append((vid, sgn))
    for c in range(1, 8):
        if c not in groups and mi[c - 1] != 0: return 0
    options = []
    for c, vs in groups.items():
        good = []
        for bits in range(1 << len(vs)):
            tot = sum(sgn * ((bits >> i) & 1)
                      for i, (vid, sgn) in enumerate(vs))
            if tot == mi[c - 1]:
                good.append((bits, vs))
        if not good: return 0
        options.append(good)
    cnt = 0
    for combo in itertools.product(*options) if options else [()]:
        xass = {}
        for (bits, vs) in combo:
            for i, (vid, sgn) in enumerate(vs):
                xass[vid] = (bits >> i) & 1
        for fb in range(1 << len(freebits)):
            for i, vid in enumerate(freebits):
                xass[vid] = (fb >> i) & 1
            if sum(xass.values()) % 2 != sum_par: continue
            exps = [(2 * q) % 32 for q in P] + \
                   [atoms[vid][0] + 16 * xass[vid]
                    for vid in range(len(atoms))]
            # pairs: value factor is (1-z^{2q}); as element exps we
            # use the level-16 exponent directly in exact check
            if exact_is(exps, 2):
                cnt += 1
    if cnt:
        CONSTA[tuple(mi)] = CONSTA.get(tuple(mi), 0) + cnt
    return cnt

def case_b():
    """multiset shell with one doubled point, value 4."""
    total = 0
    for fd in FIBERS:
        for kind in ('dblalone', 'dblanti'):
            used = 2 if kind == 'dblalone' else 3
            vd = 2 * V[fd] if kind == 'dblalone' else \
                V[fd] + V[(2 * fd) % 32]
            rest0 = [f for f in FIBERS if f != fd]
            for p in range(0, 8):
                s = 16 - used - 2 * p
                if s < 0 or s > len(rest0): continue
                for P in itertools.combinations(rest0, p):
                    vP = vd + sum(V[(2 * q) % 32] for q in P)
                    if vP > 32: continue
                    rest = [f for f in rest0 if f not in P]
                    for S in itertools.combinations(rest, s):
                        if vP + sum(V[e] for e in S) != 32: continue
                        if kind == 'dblalone':
                            base = 2 * fd + \
                                sum(2 * q + 16 for q in P) + sum(S)
                        else:
                            base = 3 * fd + 16 + \
                                sum(2 * q + 16 for q in P) + sum(S)
                        if base % 16 != 0: continue
                        sum_par = ((-base // 16) % 2 + 2) % 2
                        atoms = [(fd, kind)] + \
                                [(e, 'half') for e in S]
                        # log base: value = 4 /
                        #  [(1-z^fd)^k * (1-z^{2fd})^[anti] *
                        #   pairs * S-bases]
                        logC = np.full(8, math.log(4.0))
                        if kind == 'dblalone':
                            logC -= 2 * L1[fd]
                        else:
                            logC -= L1[fd] + L1[(2 * fd) % 32]
                        for q in P: logC -= L1[(2 * q) % 32]
                        for e in S: logC -= L1[e]
                        total += count_config_b(
                            atoms, P, logC, sum_par)
    return total

def count_config_b(atoms, P, logC, sum_par):
    m = PINV @ logC
    if np.linalg.norm(M7 @ m - logC) > 1e-8: return 0
    mi = np.rint(m)
    if np.max(np.abs(m - mi)) > 1e-6: return 0
    mi = mi.astype(int)
    CONSTB.setdefault(tuple(mi), 0)
    groups, freebits = {}, []
    for vid, (f, kind) in enumerate(atoms):
        cidx, sgn = canon(f)
        co = (2 if kind == 'dblalone' else 1) * sgn
        pw = 0 if kind == 'dblalone' else 1
        if cidx is None: freebits.append((vid, pw))
        else: groups.setdefault(cidx, []).append((vid, co, pw))
    for c in range(1, 8):
        if c not in groups and mi[c - 1] != 0: return 0
    options = []
    for c, vs in groups.items():
        good = []
        for bits in range(1 << len(vs)):
            tot = sum(co * ((bits >> i) & 1)
                      for i, (vid, co, pw) in enumerate(vs))
            if tot == mi[c - 1]:
                good.append((bits, vs))
        if not good: return 0
        options.append(good)
    cnt = 0
    for combo in itertools.product(*options) if options else [()]:
        xass = {}
        for (bits, vs) in combo:
            for i, (vid, co, pw) in enumerate(vs):
                xass[vid] = (bits >> i) & 1
        for fb in range(1 << len(freebits)):
            for i, (vid, pw) in enumerate(freebits):
                xass[vid] = (fb >> i) & 1
            par = sum(xass.get(vid, 0)
                      for vid, (f, kind) in enumerate(atoms)
                      if kind != 'dblalone')
            if par % 2 != sum_par: continue
            exps = [x for q in P for x in ((2 * q) % 32,)]
            for vid, (f, kind) in enumerate(atoms):
                side = 16 * xass.get(vid, 0)
                if kind == 'half':
                    exps.append(f + side)
                elif kind == 'dblalone':
                    exps += [f + side, f + side]
                else:
                    exps += [f + side, f + side, f + 16 - side]
            if exact_is(exps, 4):
                cnt += 1
    if cnt:
        CONSTB[tuple(mi)] = CONSTB.get(tuple(mi), 0) + cnt
    return cnt

a = case_a()
b = case_b()
liveA = {m: c for m, c in CONSTA.items() if c}
liveB = {m: c for m, c in CONSTB.items() if c}
silA = all(not any(m[e - 1] for e in (1, 3, 5, 7)) for m in liveA)
silB = all(not any(m[e - 1] for e in (1, 3, 5, 7)) for m in liveB)
ok = (a == 8 and b == 5956 and a + b == 5964
      and silA and silB and len(liveA) == 5 and len(liveB) == 57
      and max(max(m) for m in liveB) == 2)
print(f"[{'PASS' if ok else 'FAIL'}] (b)-fiber(4) derived = "
      f"{a + b} = {a} (real, value-2 eq) + {b} (multiset shell); "
      f"silence law holds in both cases ({len(liveA)}/{len(liveB)} "
      f"contributing m, range extended to +-2)")
print("ALL PASS" if ok else "1 FAILURES")
sys.exit(0 if ok else 1)
