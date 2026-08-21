"""Gate: attainment of the generalized-secant bound by one syndrome
at every stratum of (16,7), and the joint extremizer.

Claim.  At every stratum (ell, h) with 2 ell + h = k+1, the
generalized-secant bound on the number of vanishing collision
functionals is
    C(m-1,ell-1) 2^h C(m-ell,h) + (C(m,ell)-C(m-1,ell-1)) 2^{h-1}
    C(m-ell-1,h-1),
whose ratio to the stratum total is (2ell+h)/(2m) = (k+1)/s; and
the same point-divisor syndrome (evaluation vectors at -1/t0,
mu/lambda = 1/q0) attains the bound at all strata simultaneously.

Method.  For both primes 65537 and 97 the gate builds the stratum
functionals explicitly, evaluates the two explicit point-divisor
syndromes, optimizes exactly over the 2-dimensional annihilator
span, and uses random syndromes as a negative control (they must
fall strictly below the bound).
See notes/proximity_clean/STAR-MAXIMUM-GENERAL.md sections 9-10.
"""

GATE = {
    "labels": ["cons:joint", "cons:gensecant"],
    "notes": "generalized-secant bound attained by one syndrome at "
             "every stratum of (16,7), both primes: ratio (k+1)/s at "
             "every (ell,h), one point-divisor syndrome attains all "
             "strata simultaneously; annihilator-exact optimum + "
             "random probes as control",
    "status": "FRONTIER",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": [],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_stratum_rate.py",
}

from itertools import combinations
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
        for i in range(upto,0,-1): e[i]=(e[i]+x*e[i-1])%p
    return e




def polymul(a, b, p):
    out = [0]*(len(a)+len(b)-1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i+j] = (out[i+j] + x*y) % p
    return out


def run_stratum(p, ell, h, s=16, k=7, verbose=True):
    # cell geometry from (s, k): m fibers, cores are r-subsets,
    # syndrome dimension 2r+3 split as odd r+2 / even r+1
    m = s // 2
    r = (k - 1) // 2
    assert 2*ell + h == k + 1
    dom = subgroup(p, s); dom_h = subgroup(p, m)
    fib = lambda x: x*x % p
    d_o, d_e = r + 2, r + 1
    cores = list(combinations(dom_h, ell)) if ell else [()]
    roots_of = {y: [x for x in dom if fib(x) == y] for y in dom_h}
    vecs, tags = [], []
    for Y in cores:
        EY = esym(p, list(Y), ell)          # length ell+1
        rest = [y for y in dom_h if y not in Y]
        for hs in combinations(rest, h):
            for signs in range(1 << h):
                q = [roots_of[hs[i]][(signs >> i) & 1]
                     for i in range(h)]
                e = esym(p, q, h)           # e_0..e_h
                A = [((-1)**u % p) * e[2*u] % p
                     for u in range(h//2 + 1)]
                B = [((-1)**u % p) * e[2*u+1] % p
                     for u in range((h+1)//2)] or [0]
                Ao = polymul(A, EY, p)
                Be = polymul(B, EY, p) if any(B) else [0]
                vo = (Ao + [0]*d_o)[:d_o]
                ve = [(-x) % p for x in (Be + [0]*d_e)[:d_e]]
                assert len(Ao) <= d_o and len(Be) <= d_e
                vecs.append(vo + ve)
                tags.append((Y, tuple(q)))
    V = np.array(vecs, dtype=np.int64)
    total = len(V)

    # predictions
    star = comb(m-1, ell-1) if ell else 0
    predN = star * (1 << h) * comb(m-ell, h) + \
        (comb(m, ell) - star) * (1 << (h-1)) * comb(m-ell-1, h-1)

    # explicit point-divisor syndrome: t0 = dom_h[0], q0 = root
    t0 = dom_h[0]
    inv_t0 = pow(t0, p-2, p)
    results = {}
    for q0 in roots_of[t0]:
        lam = 1
        mu = pow(q0, p-2, p)
        bo = [lam * pow((-inv_t0) % p, j, p) % p
              for j in range(d_o)]
        be = [mu * pow((-inv_t0) % p, j, p) % p
              for j in range(d_e)]
        b = np.array(bo + be, dtype=np.int64)
        N = int(np.sum((V @ b) % p == 0))
        results[q0] = N
    # exact optimum over the 2-dim annihilator span{(v,0),(0,w)}
    v_ = [pow((-inv_t0) % p, j, p) for j in range(d_o)]
    w_ = [pow((-inv_t0) % p, j, p) for j in range(d_e)]
    Amat = np.array([v_ + [0]*d_e, [0]*d_o + w_], dtype=np.int64)
    W = (V @ Amat.T) % p
    zero = np.all(W == 0, axis=1)
    base = int(zero.sum())
    cls = Counter()
    for x, y in W[~zero]:
        if x % p:
            iv = pow(int(x), p-2, p)
            cls[int(y)*iv % p] += 1
        else:
            cls['inf'] += 1
    best_ann = base + (max(cls.values()) if cls else 0)
    # random probes
    rng = random.Random(9)
    rmax = 0
    for _ in range(4000):
        b = np.array([rng.randrange(p) for _ in range(d_o + d_e)],
                     dtype=np.int64)
        rmax = max(rmax, int(np.sum((V @ b) % p == 0)))
    ok = all(N == predN for N in results.values()) and \
        best_ann == predN and rmax < predN
    if verbose:
        print(f"  stratum (ell={ell}, h={h}) p={p}: total {total}, "
              f"predicted sup {predN} "
              f"(ratio {predN}/{total} = "
              f"{predN/total:.4f})")
        print(f"    explicit b_q0 counts: "
              f"{sorted(results.values())} "
              f"[both = pred: "
              f"{all(N == predN for N in results.values())}]")
        print(f"    annihilator-exact best {best_ann}, "
              f"in-flat {base}; random-b max {rmax}  "
              f"[{'OK' if ok else 'FAIL'}]")
    return ok


def main():
    print("=== stratum sweep (16,7): generalized-secant bound attained "
          "at every stratum ===")
    allok = True
    for p in (65537, 97):
        for (ell, h) in [(3, 2), (2, 4), (1, 6), (0, 8)]:
            allok &= run_stratum(p, ell, h)
    print(f"\nGATE STRATUM-RATE: {'ALL PASS' if allok else 'FAIL'}")
    return allok


if __name__ == "__main__":
    import sys
    sys.exit(0 if main() else 1)
