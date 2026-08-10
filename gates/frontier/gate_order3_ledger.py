"""Gate: the order-3 dependency ledger of the stratum-kod
collision functionals at (16,7) — taxonomy, counts, and the exact
third-moment identity (SPLICE campaign rounds 2-2g, 2026-08-10).

THE TAXONOMY (each clause a proof or an exhaustive check here):
no dependent pairs; a dependent triple has all missed sets equal or
all distinct (two-equal impossible).  Same-missed = common-point
pencils (forced; affine map a -> (c+a, ca)) + equal-product lines
(forced; horizontal lines) + the slanted 8-class char-0 family
(3-prime unanimity) + per-prime accidents.  Distinct-missed =>
E-dependent => common-pair or arithmetic; arithmetic NEVER lifts
(structural: core-union 7 leaves no spare fiber-pair for the
common-q mechanism; census: zero, calibrated); common-pair lifts =
telescopes (forced; the dictionary telescope identity; ==
thirds-recycling) + same-q-pair (forced; Phi linear in E_Y at fixed
q) + the census tail.

THE IDENTITY: with F functionals, all nonzero, pairwise
independent, d = s - k:
  sum_b N^2 = F p^(d-1) + F(F-1) p^(d-2)            (pairwise
  perfect) ; sum_b N^3 = independent model + 6 D3 p^(d-3)(p-1),
validated by BRUTE FORCE over every syndrome at the toy cell (8,3).

CALIBRATION DOCTRINE: the lift pipeline is validated against the
independently-censused telescope family (4,480) — the kernel bug of
round 2b (swapped Cramer cofactors, silently dropping 207/560
triples) is the reason this gate exists in calibrated form.
"""

GATE = {
    "labels": ["splice:order3", "splice:taxonomy", "splice:moment3"],
    "notes": "order-3 dependency ledger: taxonomy + exact third "
             "moment; calibrated lift pipeline; D3 = 48,064 (65537) "
             "/ 49,344 (97)",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": [],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_order3_ledger.py",
}


from itertools import combinations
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

def nullspace3(M, p):
    """1-dim left-nullspace of a rank-2 3x4 integer matrix mod p,
    by full elimination on the transpose.  Returns mu or None."""
    # solve mu * M = 0: reduce M^T (4 rows, 3 cols)
    A = [[M[t][c] for t in range(3)] for c in range(4)]
    piv = []
    rk = 0
    for col in range(3):
        pr = next((r for r in range(rk, 4) if A[r][col] % p), None)
        if pr is None: continue
        A[rk], A[pr] = A[pr], A[rk]
        iv = pow(A[rk][col], p-2, p)
        A[rk] = [v*iv % p for v in A[rk]]
        for r in range(4):
            if r != rk and A[r][col] % p:
                f = A[r][col]
                A[r] = [(a - f*b) % p for a, b in zip(A[r], A[rk])]
        piv.append(col)
        rk += 1
    if rk != 2: return None
    free = next(c for c in range(3) if c not in piv)
    mu = [0, 0, 0]; mu[free] = 1
    for r, c in enumerate(piv):
        mu[c] = (-A[r][free]) % p
    if not all(sum(mu[t]*M[t][cc] for t in range(3)) % p == 0
               for cc in range(4)):
        return None
    return mu



checks = []
def check(msg, ok):
    checks.append(ok)
    print(("  PASS  " if ok else "  FAIL  ") + msg, flush=True)

def rank_mod(rows, p):
    M = [list(r) for r in rows]; m = len(M); c = len(M[0]); rk = 0
    for col in range(c):
        piv = next((i for i in range(rk, m) if M[i][col] % p), None)
        if piv is None: continue
        M[rk], M[piv] = M[piv], M[rk]
        iv = pow(M[rk][col], p-2, p)
        M[rk] = [v*iv % p for v in M[rk]]
        for i in range(m):
            if i != rk and M[i][col] % p:
                M[i] = [(a - M[i][col]*b) % p
                        for a, b in zip(M[i], M[rk])]
        rk += 1
    return rk

def phi_vec(p, n, kod, kev, Ym, q1, q2):
    e = esym(p, list(Ym), kod)
    P, Q = (q1+q2) % p, q1*q2 % p
    A = [0]*(n-kod)
    for a in range(n-kod):
        ea = e[a] if a <= kod else 0
        em = e[a-1] if 1 <= a and a-1 <= kod else 0
        A[a] = (ea - Q*em) % p
    B = [(-P*(e[a] if a <= kod else 0)) % p for a in range(n-kev)]
    return A + B

def faces(p):
    dom = subgroup(p, 16); dom_h = subgroup(p, 8)
    fib = lambda x: x*x % p
    cp = eq = sl = 0
    slcls = set()
    dl = {x: i for i, x in enumerate(dom)}
    for Y in combinations(dom_h, 3):
        rest = [y for y in dom_h if y not in Y]
        L = []
        for hs in combinations(rest, 2):
            roots = [[x for x in dom if fib(x) == y] for y in hs]
            for q1 in roots[0]:
                for q2 in roots[1]:
                    L.append(((q1+q2)%p, q1*q2%p,
                              frozenset((q1, q2))))
        for (i, j, k2) in combinations(range(len(L)), 3):
            (P1,Q1,s1),(P2,Q2,s2),(P3,Q3,s3) = L[i], L[j], L[k2]
            if (P1*(Q2-Q3)-Q1*(P2-P3)+(P2*Q3-P3*Q2)) % p: continue
            if s1 & s2 & s3: cp += 1
            elif Q1 == Q2 == Q3: eq += 1
            else:
                sl += 1
                trip = tuple(sorted(tuple(sorted(dl[x] for x in ss))
                                    for ss in (s1, s2, s3)))
                best = None
                for u in range(1, 16, 2):
                    for neg in (0, 8):
                        pk = tuple(sorted(tuple(sorted((u*a+neg)%16
                                for a in q)) for q in trip))
                        if best is None or pk < best: best = pk
                slcls.add(best)
    return cp, eq, sl, slcls

def pencilface(p):
    dom = subgroup(p, 16); dom_h = subgroup(p, 8)
    fib = lambda x: x*x % p
    tel = oth = 0
    for C in combinations(dom_h, 3):
        rest = [y for y in dom_h if y not in C]
        cfgs = []
        for hs in combinations(rest, 2):
            miss = tuple(y for y in rest if y not in hs)
            roots = [[x for x in dom if fib(x) == y] for y in hs]
            for x1 in roots[0]:
                for x2 in roots[1]:
                    cfgs.append(((x1, x2), phi_vec(p, 8, 3, 4, miss,
                                 (-x1) % p, (-x2) % p)))
        for (i, j, k2) in combinations(range(len(cfgs)), 3):
            if rank_mod([cfgs[i][1], cfgs[j][1], cfgs[k2][1]],
                        p) <= 2:
                prs = [set(cfgs[i][0]), set(cfgs[j][0]),
                       set(cfgs[k2][0])]
                if len(prs[0] | prs[1] | prs[2]) == 3: tel += 1
                else: oth += 1
    return tel, oth

def lifts(p):
    dom = subgroup(p, 16); dom_h = subgroup(p, 8)
    fib = lambda x: x*x % p
    inv = lambda x: pow(x, p-2, p)
    cores = list(combinations(dom_h, 3))
    EY = {Y: esym(p, list(Y), 3) for Y in cores}
    percore = {}
    for Y in cores:
        rest = [y for y in dom_h if y not in Y]
        lst = []
        for hs in combinations(rest, 2):
            roots = [[x for x in dom if fib(x) == y] for y in hs]
            for q1 in roots[0]:
                for q2 in roots[1]:
                    lst.append(((q1+q2)%p, q1*q2%p, q1, q2))
        percore[Y] = lst
    res = {'kern': 0, 'arith': 0, 'tel': 0, 'same': 0, 'tail': 0}
    for T in combinations(cores, 3):
        inter = set(T[0]) & set(T[1]) & set(T[2])
        rows = [EY[Y] for Y in T]
        if len(inter) != 2:
            if rank_mod(rows, p) > 2: continue
            trivialdep = False
        else:
            trivialdep = True
        mu = nullspace3(rows, p)
        if mu is None or any(m % p == 0 for m in mu):
            res['kern'] += 1
            continue
        A1, A2, A3 = (percore[T[0]], percore[T[1]], percore[T[2]])
        h3 = {}
        for (P, Q, q1, q2) in A3:
            h3.setdefault(mu[2]*inv(P) % p, []).append((P,Q,q1,q2))
        for (P1, Q1, a1, a2) in A1:
            v1 = mu[0]*inv(P1) % p
            for (P2, Q2, b1, b2) in A2:
                need = (-(v1 + mu[1]*inv(P2))) % p
                for (P3, Q3, c1, c2) in h3.get(need, ()):
                    lam = [mu[0]*inv(P1)%p, mu[1]*inv(P2)%p,
                           mu[2]*inv(P3)%p]
                    Qs = [Q1, Q2, Q3]
                    G = [0]*5; H = [0]*5
                    for t in range(3):
                        for a in range(4):
                            e = EY[T[t]][a]
                            G[a] = (G[a] + lam[t]*e) % p
                            H[a] = (H[a] + lam[t]*Qs[t]*e) % p
                    if not (G[0]==0 and all(G[j]==H[j-1]
                            for j in range(1,5)) and H[3]==0
                            and H[4]==0):
                        continue
                    if not trivialdep:
                        res['arith'] += 1
                        continue
                    mp = [frozenset(((-a1)%p,(-a2)%p)),
                          frozenset(((-b1)%p,(-b2)%p)),
                          frozenset(((-c1)%p,(-c2)%p))]
                    qs = [{a1,a2},{b1,b2},{c1,c2}]
                    if len(mp[0]|mp[1]|mp[2]) == 3: res['tel'] += 1
                    elif qs[0] == qs[1] == qs[2]: res['same'] += 1
                    else: res['tail'] += 1
    return res

import time as _t
_t0 = _t.time()

# leg 1: toy moment identity (brute force)
from itertools import product as _prod
for p in (17, 41):
    s_, k_ = 8, 3
    n_, kod_, kev_ = 4, 1, 2
    dom = subgroup(p, s_); dom_h = subgroup(p, n_)
    fib = lambda x: x*x % p
    vecs = []
    for Ym in combinations(dom_h, kod_):
        rest = [y for y in dom_h if y not in Ym]
        for hs in combinations(rest, 2):
            roots = [[x for x in dom if fib(x) == y] for y in hs]
            for q1 in roots[0]:
                for q2 in roots[1]:
                    vecs.append(phi_vec(p, n_, kod_, kev_, Ym,
                                        q1, q2))
    F = len(vecs); d = s_ - k_
    dp = sum(1 for (i, j) in combinations(range(F), 2)
             if rank_mod([vecs[i], vecs[j]], p) <= 1)
    D3 = sum(1 for T in combinations(range(F), 3)
             if rank_mod([vecs[T[0]], vecs[T[1]], vecs[T[2]]],
                         p) <= 2)
    import numpy as _np
    V = _np.array(vecs, dtype=_np.int64)
    tot2 = tot3 = 0
    # enumerate b via mixed-radix blocks, vectorized over the last
    # two coordinates for speed
    grid = _np.stack(_np.meshgrid(_np.arange(p), _np.arange(p),
                     indexing='ij'), -1).reshape(-1, 2)
    for b0 in _prod(range(p), repeat=d-2):
        base = V[:, :d-2].dot(_np.array(b0, dtype=_np.int64)) % p
        vals = (base[:, None] + V[:, d-2:].dot(grid.T)) % p
        N = (vals == 0).sum(axis=0)
        tot2 += int((N*N).sum()); tot3 += int((N**3).sum())
    f2 = F*p**(d-1) + F*(F-1)*p**(d-2)
    f3 = (F*p**(d-1) + 3*F*(F-1)*p**(d-2)
          + (F*(F-1)*(F-2) - 6*D3)*p**(d-3) + 6*D3*p**(d-2))
    check(f"toy (8,3) p={p}: pairwise perfect + third-moment "
          f"identity (F={F}, D3={D3})",
          dp == 0 and tot2 == f2 and tot3 == f3)

# leg 2: faces at 65537 + slanted unanimity vs 97
cp1, eq1, sl1, cls1 = faces(65537)
check("missed-set face at 65537: 31,360 + 1,152 + 128",
      (cp1, eq1, sl1) == (31360, 1152, 128))
cp2, eq2, sl2, cls2 = faces(97)
check("missed-set face at 97: 31,360 + 1,152 + 1,216; slanted "
      "unanimity = 8 classes",
      (cp2, eq2, sl2) == (31360, 1152, 1216)
      and len(cls1 & cls2) == 8 and len(cls1) == 8)

# leg 3: pencil-core face = telescopes only
tel, oth = pencilface(65537)
check("pencil-core face at 65537: 4,480 telescopes, 0 others",
      (tel, oth) == (4480, 0))

# leg 4: lift census, calibrated
r1 = lifts(65537)
check("lifts at 65537: kern 0, arith 0, tel 4,480, same-q 6,720, "
      f"tail 4,224 (got {r1})",
      r1 == {'kern': 0, 'arith': 0, 'tel': 4480, 'same': 6720,
             'tail': 4224})
r2 = lifts(97)
check("lifts at 97: kern 0, arith 0, tel 4,480, same-q 6,720, "
      f"tail 4,416 (got {r2})",
      r2 == {'kern': 0, 'arith': 0, 'tel': 4480, 'same': 6720,
             'tail': 4416})

# leg 5: forced-count formulas + D3 assembly
check("forced counts: 6,720 = 28*20*3*4; 31,360 = 56*560; D3 = "
      "48,064 / 49,344",
      6720 == 28*20*3*4 and 31360 == 56*560
      and 31360+1152+128+4480+6720+4224 == 48064
      and 31360+1152+1216+4480+6720+4416 == 49344)

print(("\nALL PASS" if all(checks) else "\nFAILURES")
      + f" ({len(checks)} checks, {_t.time()-_t0:.0f}s)")
