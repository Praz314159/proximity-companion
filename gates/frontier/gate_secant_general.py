"""Gate: the generalized secant lemma A*.

Forms F(q) = <alpha, e(q)> on h-subsets (distinct fibers) of the
2M-point domain over M fibers.  Verifies, by exhaustive projective
form enumeration at the primes 17 and 97:
  (1) max zeros = PV = 2^{h-1} C(M-1, h-1) at every tested (M, h);
  (2) equality classification: point forms only for M >= h+1;
      point forms + the two sign forms at M = h (the sign class =
      the multiplicative bucket condition prod q = const, the
      bucket species tying the divisor species at the pair-free
      stratum);
  (3) Lemma A*2 evidence: max common zeros of non-proportional
      form pairs = the point-pair value 2^{h-2} C(M-2, h-2)
      (structured point-pair scan + sampled random pairs;
      proportional pairs excluded).
The exhaustive legs enumerate every projective form; at p = 97 the
enumeration is kept to h <= 3 plus the M = h = 4 sign-form cell
(97^h forms).  The A*2 leg is a sampled scan, not an enumeration.
See notes/proximity_clean/STAR-MAXIMUM-GENERAL.md sections 10-11
(A*2 proven there via the base-point trichotomy); this gate is the
standing verification of a theorem that lives outside the mainline.
"""

GATE = {
    "labels": ["cons:gensecant", "splice:secant-general"],
    "notes": "generalized secant lemma A* by exhaustive projective form "
             "enumeration at p=17 and p=97: max zeros 2^{h-1} C(M-1,h-1), "
             "equality = point forms (+ sign forms at M=h), non- "
             "proportional pairs share <= 2^{h-2} C(M-2,h-2) zeros "
             "(sampled scan)",
    "status": "FRONTIER",
    "runtime": "cpu-seconds",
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


PRIMES = [17, 97]


def roots_table(p):
    dom = subgroup(p, 16)
    domh = subgroup(p, 8)
    return domh, {y: [x for x in dom if x*x % p == y] for y in domh}


def build(p, M, h):
    domh, roots = roots_table(p)
    fibs = domh[:M]
    cfg = []
    for hs in combinations(fibs, h):
        for signs in product(*[roots[y] for y in hs]):
            cfg.append(esym(p, list(signs), h))
    R = [x for y in fibs for x in roots[y]]
    return np.array(cfg, dtype=np.int64), R


def point_form(p, q0, h):
    rho = (-pow(q0, p-2, p)) % p
    return tuple(pow(rho, j, p) for j in range(h+1))


def is_point(p, a, R, h):
    for q0 in R:
        v = point_form(p, q0, h)
        if all((a[i]*v[j] - a[j]*v[i]) % p == 0
               for i in range(h+1) for j in range(i+1, h+1)):
            return True
    return False


def is_sign(a, h):
    return all(x == 0 for x in a[1:h]) and a[0] and a[h]


def spectrum_leg(p, M, h, batch=1 << 16):
    """Exhaustive: every projective form (leading coefficient 1)
    is evaluated on all configurations, in batches."""
    E, R = build(p, M, h)
    PV = (1 << (h-1)) * comb(M-1, h-1)
    tops = []
    for lead in range(h+1):
        free = h - lead
        n = p ** free
        for start in range(0, n, batch):
            idx = np.arange(start, min(n, start + batch), dtype=np.int64)
            A = np.zeros((len(idx), h+1), dtype=np.int64)
            A[:, lead] = 1
            rem = idx.copy()
            for j in range(free):
                A[:, lead + 1 + j] = rem % p
                rem //= p
            C = np.sum((E @ A.T) % p == 0, axis=0)
            if int(C.max()) > PV:
                a = tuple(int(x) for x in A[int(C.argmax())])
                print(f"  !! p={p} (M={M},h={h}) form {a} exceeds PV "
                      f"({int(C.max())} > {PV})")
                return False
            for i in np.nonzero(C == PV)[0]:
                tops.append(tuple(int(x) for x in A[i]))
    npoint = sum(1 for a in tops if is_point(p, a, R, h))
    nsign = sum(1 for a in tops
                if is_sign(a, h) and not is_point(p, a, R, h))
    other = len(tops) - npoint - nsign
    want_sign = 2 if M == h else 0
    ok = (npoint == 2*M and nsign == want_sign and other == 0)
    print(f"  spectrum p={p} (M={M}, h={h}): PV {PV}; maximizers "
          f"{len(tops)} = {npoint} point + {nsign} sign "
          f"(+{other} other) [{'OK' if ok else 'FAIL'}]")
    return ok


def pair_leg(p, M, h, ntrial=20000):
    """Sampled scan (not exhaustive): all point-form pairs, plus
    random non-proportional pairs and point-vs-random pairs."""
    E, R = build(p, M, h)
    bound = (1 << (h-2)) * comb(M-2, h-2)
    pf = {q0: np.array(point_form(p, q0, h), dtype=np.int64)
          for q0 in R}
    def prop(a, b):
        n = len(a)
        return all((int(a[i])*int(b[j]) - int(a[j])*int(b[i]))
                   % p == 0
                   for i in range(n) for j in range(i+1, n))
    best = 0
    for q0, q1 in combinations(R, 2):
        if q0*q0 % p == q1*q1 % p: continue
        c = int(np.sum(((E @ pf[q0]) % p == 0)
                       & ((E @ pf[q1]) % p == 0)))
        best = max(best, c)
    ok_struct = best == bound
    rng = random.Random(3)
    for _ in range(ntrial):
        a0 = np.array([rng.randrange(p) for _ in range(h+1)],
                      dtype=np.int64)
        a1 = np.array([rng.randrange(p) for _ in range(h+1)],
                      dtype=np.int64)
        if not a0.any() or not a1.any() or prop(a0, a1): continue
        c = int(np.sum(((E @ a0) % p == 0)
                       & ((E @ a1) % p == 0)))
        best = max(best, c)
    for q0 in R:
        z0 = (E @ pf[q0]) % p == 0
        for _ in range(1000):
            a1 = np.array([rng.randrange(p)
                           for _ in range(h+1)], dtype=np.int64)
            if not a1.any() or prop(pf[q0], a1): continue
            c = int(np.sum(z0 & ((E @ a1) % p == 0)))
            best = max(best, c)
    ok = best <= bound
    print(f"  A*2 sampled scan p={p} (M={M}, h={h}): max non-prop "
          f"common zeros {best} vs point-pair bound {bound} "
          f"[{'OK' if ok and ok_struct else 'FAIL'}]")
    return ok and ok_struct


SPECTRUM_CELLS = {
    17: [(6, 2), (5, 4), (6, 4), (4, 4)],
    97: [(6, 2), (8, 2), (3, 3), (5, 3), (6, 3), (4, 4)],
}
PAIR_CELLS = [(6, 2), (5, 3), (6, 3), (5, 4), (6, 4), (8, 4), (4, 4)]


if __name__ == '__main__':
    ok = True
    for p in PRIMES:
        for (M, h) in SPECTRUM_CELLS[p]:
            ok &= spectrum_leg(p, M, h)
    for p in PRIMES:
        for (M, h) in PAIR_CELLS:
            ok &= pair_leg(p, M, h)
    print(f"\nGATE SECANT-GENERAL: {'ALL PASS' if ok else 'FAIL'}")
