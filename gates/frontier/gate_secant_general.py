"""Gate: the generalized secant lemma A* (SPLICE round 8,
2026-08-11).

Forms F(q) = <alpha, e(q)> on h-subsets (distinct fibers) of the
2M-point domain over M fibers.  Verifies, by EXHAUSTIVE projective
form enumeration at p = 17:
  (1) max zeros = PV = 2^{h-1} C(M-1, h-1) at every tested (M, h);
  (2) equality classification: point forms only for M >= h+1;
      point forms + the two sign forms at M = h (the sign class =
      the multiplicative bucket condition prod q = const — the
      bucket species tying the divisor species at the pair-free
      stratum);
  (3) Lemma A*2 evidence: max common zeros of NON-PROPORTIONAL
      form pairs = the point-pair value 2^{h-2} C(M-2, h-2)
      (structured + random scans; proportional pairs excluded).
See notes/proximity_clean/STAR-MAXIMUM-GENERAL.md section 10.
A*2 is proven in full (the base-point trichotomy, note section
11) — Lemma A* and the per-stratum theorem are unconditional at
every stratum; this gate is their standing verification.
"""

GATE = {
    "labels": ["cons:gensecant", "splice:secant-general"],
    "notes": "generalized secant lemma A* by exhaustive projective form "
             "enumeration at p=17: max zeros 2^{h-1} C(M-1,h-1), "
             "equality = point forms (+ sign forms at M=h), non- "
             "proportional pairs share <= 2^{h-2} C(M-2,h-2) zeros",
    "status": "PROVEN+GATED",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": [],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_secant_general.py",
}

from itertools import combinations, product
from collections import Counter
from math import comb
import numpy as np, random


def _factor(m):
    fs, d = [], 2
    while m > 1:
        while m % d == 0: fs.append(d); m //= d
        d += 1
    return fs

def subgroup(p, m):
    for c in range(2, p):
        x = pow(c, (p-1)//m, p)
        if all(pow(x, m//q, p) != 1 for q in set(_factor(m))):
            return [pow(x, i, p) for i in range(m)]

def esym(p, xs, upto):
    e = [1]+[0]*upto
    for x in xs:
        for i in range(upto, 0, -1):
            e[i] = (e[i]+x*e[i-1]) % p
    return e


P17 = 17
DOM = subgroup(P17, 16)
DOMH = subgroup(P17, 8)
ROOTS = {y: [x for x in DOM if x*x % P17 == y] for y in DOMH}


def build(M, h):
    fibs = DOMH[:M]
    cfg = []
    for hs in combinations(fibs, h):
        for signs in product(*[ROOTS[y] for y in hs]):
            cfg.append(esym(P17, list(signs), h))
    R = [x for y in fibs for x in ROOTS[y]]
    return np.array(cfg, dtype=np.int64), R


def point_form(q0, h):
    rho = (-pow(q0, P17-2, P17)) % P17
    return tuple(pow(rho, j, P17) for j in range(h+1))


def is_point(a, R, h):
    for q0 in R:
        v = point_form(q0, h)
        if all((a[i]*v[j] - a[j]*v[i]) % P17 == 0
               for i in range(h+1) for j in range(i+1, h+1)):
            return True
    return False


def is_sign(a, h):
    return all(x == 0 for x in a[1:h]) and a[0] and a[h]


def spectrum_leg(M, h):
    E, R = build(M, h)
    PV = (1 << (h-1)) * comb(M-1, h-1)
    tops = []
    for lead in range(h+1):
        for rest in product(range(P17), repeat=h-lead):
            a = tuple([0]*lead + [1] + list(rest))
            al = np.array(a, dtype=np.int64)
            c = int(np.sum((E @ al) % P17 == 0))
            if c > PV:
                print(f"  !! (M={M},h={h}) form {a} exceeds PV "
                      f"({c} > {PV})")
                return False
            if c == PV:
                tops.append(a)
    npoint = sum(1 for a in tops if is_point(a, R, h))
    nsign = sum(1 for a in tops
                if is_sign(a, h) and not is_point(a, R, h))
    other = len(tops) - npoint - nsign
    want_sign = 2 if M == h else 0
    ok = (npoint == 2*M and nsign == want_sign and other == 0)
    print(f"  spectrum (M={M}, h={h}): PV {PV}; maximizers "
          f"{len(tops)} = {npoint} point + {nsign} sign "
          f"(+{other} other) [{'OK' if ok else 'FAIL'}]")
    return ok


def pair_leg(M, h, ntrial=20000):
    E, R = build(M, h)
    bound = (1 << (h-2)) * comb(M-2, h-2)
    pf = {q0: np.array(point_form(q0, h), dtype=np.int64)
          for q0 in R}
    def prop(a, b):
        n = len(a)
        return all((int(a[i])*int(b[j]) - int(a[j])*int(b[i]))
                   % P17 == 0
                   for i in range(n) for j in range(i+1, n))
    best = 0
    for q0, q1 in combinations(R, 2):
        if q0*q0 % P17 == q1*q1 % P17: continue
        c = int(np.sum(((E @ pf[q0]) % P17 == 0)
                       & ((E @ pf[q1]) % P17 == 0)))
        best = max(best, c)
    ok_struct = best == bound
    rng = random.Random(3)
    for _ in range(ntrial):
        a0 = np.array([rng.randrange(P17) for _ in range(h+1)],
                      dtype=np.int64)
        a1 = np.array([rng.randrange(P17) for _ in range(h+1)],
                      dtype=np.int64)
        if not a0.any() or not a1.any() or prop(a0, a1): continue
        c = int(np.sum(((E @ a0) % P17 == 0)
                       & ((E @ a1) % P17 == 0)))
        best = max(best, c)
    for q0 in R:
        z0 = (E @ pf[q0]) % P17 == 0
        for _ in range(1000):
            a1 = np.array([rng.randrange(P17)
                           for _ in range(h+1)], dtype=np.int64)
            if not a1.any() or prop(pf[q0], a1): continue
            c = int(np.sum(z0 & ((E @ a1) % P17 == 0)))
            best = max(best, c)
    ok = best <= bound
    print(f"  A*2 (M={M}, h={h}): max non-prop common zeros "
          f"{best} vs point-pair bound {bound} "
          f"[{'OK' if ok and ok_struct else 'FAIL'}]")
    return ok and ok_struct


if __name__ == '__main__':
    ok = True
    for (M, h) in [(6, 2), (5, 4), (6, 4), (4, 4)]:
        ok &= spectrum_leg(M, h)
    for (M, h) in [(6, 2), (5, 3), (6, 3), (5, 4), (6, 4),
                   (8, 4), (4, 4)]:
        ok &= pair_leg(M, h)
    print(f"\nGATE SECANT-GENERAL: {'ALL PASS' if ok else 'FAIL'}")
