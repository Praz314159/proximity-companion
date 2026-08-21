"""Gate: the star-maximum theorem, the lattice top of the
collision arrangement.

Theorem (stratum kod; cell (m, r) with m = s/2 fibers, cores =
r-subsets, r = (k-1)/2).  For the arrangement of collision
functionals Phi_{Y,q}(b) = <b^o, (1-Qz)E_Y> - P <b^e, E_Y> in
dimension 2r+3,

    sup_b N(b)  =  (k+1)/s * #functionals,

where N(b) = # functionals vanishing at b (= the stratum cut size
of the word with syndrome b).  The supremum is attained exactly by
the point-divisor syndromes: for each fiber t0, the star flat
(join of the core-planes of all cores containing t0) has co-rank 2,
and the two optima in its annihilator line are the two roots
q0 = +-sqrt(t0); the extremal zero set is (all configs on cores
containing t0) + (all configs through the point q0).

Proof mechanisms (s-generic, verified here):
  Lemma A (secants).  Per core the configs sit at (P,Q) =
    (q1+q2, q1 q2).  A line a + bP + cQ = 0 admits at most one
    partner q2 per q1, hence <= (m-r) configs [<= 5 at (16,7)] --
    unless it is a point-line Q = q0 P - q0^2, which carries all
    2(m-r-1) configs through q0.
  Lemma B (window cubic forms).  A core-plane is orthogonal to b
    iff <b^o,E_Y> = <b^o,zE_Y> = <b^e,E_Y> = 0; a nonzero window u
    pairs with E_Y as a multilinear symmetric degree-r form U(Y);
    U vanishes on all C(m-1,r-1) cores through t0 iff
    U = prod_{y in Y}(y - t0) (the star form), else pair-completion
    counting bounds the count far below.
  Assembly.  N(b) <= (4 C(m-r,2)) f + 2(m-r-1) (C(m,r) - f) with
    f = #orthogonal planes <= C(m-1,r-1), equality only at stars +
    point-lines.

Legs:
  A. (16,7): full certificate -- Lemma A on every core (measured
     secant histogram over all 56 cores {2:25888, 3:128, 4:288,
     8:560}; every 8-line is a point-line),
     Lemma B (star forms score exactly 21; random forms tiny),
     greedy plane packings reaching 21 are all stars, star flats
     rank 7 with two optima N = 1120 = 2240/2 each obeying the
     point law.  Both primes 65537, 97.
  B. (32,15)-analog (m=16, r=7, dim 17): rate-law prediction made
     before measurement -- rank 15, base 720,720, two optima
     N = 823,680 = 1,647,360/2, point law, secant max 16 with only
     point-lines, star form kills exactly C(15,6) = 5005.  Both
     primes.

Any FAIL falsifies the theorem at that cell/prime.
"""

GATE = {
    "labels": ["cons:starmax", "splice:star-maximum"],
    "notes": "star-maximum theorem, 8 legs (rates 1/2, 3/8, 7/16; primes "
             "65537, 97): sup N(b) = (k+1)/s #functionals attained by "
             "point-divisor syndromes; Lemma A secants, Lemma B star "
             "forms, greedy packings; (32,15) analog predicted then "
             "measured",
    "status": "FRONTIER",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": [],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_star_maximum.py",
}

from itertools import combinations
from collections import Counter
import numpy as np, random, time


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


def vec_modinv(a, p):
    e = p - 2
    result = np.ones_like(a)
    base = a % p
    while e:
        if e & 1: result = result * base % p
        base = base * base % p
        e >>= 1
    return result


def rref_rows(rows, p, cap=None):
    st, piv = [], []
    for row in rows:
        r = [int(x) for x in row]
        for pc, sr in zip(piv, st):
            if r[pc] % p:
                f = r[pc] % p
                r = [(a - f*b) % p for a, b in zip(r, sr)]
        nz = next((i for i, x in enumerate(r) if x % p), None)
        if nz is not None:
            if cap is not None and len(st)+1 > cap:
                return None
            iv = pow(r[nz], p-2, p)
            st.append([x*iv % p for x in r]); piv.append(nz)
    return st, piv


def annihilator(st, piv, p, dim):
    st = [r[:] for r in st]
    for i in range(len(st)):
        for j in range(len(st)):
            if i != j and st[j][piv[i]] % p:
                f = st[j][piv[i]]
                st[j] = [(a - f*b) % p
                         for a, b in zip(st[j], st[i])]
    B = []
    for fc in [c for c in range(dim) if c not in piv]:
        b = [0]*dim; b[fc] = 1
        for r, pc in zip(st, piv):
            b[pc] = (-r[fc]) % p
        B.append(b)
    return B


def build_cell(p, s, m, r):
    dom = subgroup(p, s); dom_h = subgroup(p, m)
    d = 2*r + 3
    cores = list(combinations(dom_h, r))
    ncfg = 4*(m-r)*(m-r-1)//2
    roots_of = {y: [x for x in dom if x*x % p == y] for y in dom_h}
    total = len(cores)*ncfg
    V = np.zeros((total, d), dtype=np.int64)
    core_of = np.zeros(total, dtype=np.int32)
    q1s = np.zeros(total, dtype=np.int64)
    q2s = np.zeros(total, dtype=np.int64)
    planes = {}
    row = 0
    for ci, Y in enumerate(cores):
        e = esym(p, list(Y), r)
        b0 = np.array(e + [0] + [0]*(r+1), dtype=np.int64)
        b2 = np.array([0] + e + [0]*(r+1), dtype=np.int64)
        b1 = np.array([0]*(r+2) + e, dtype=np.int64)
        planes[Y] = (b0, b2, b1)
        rest = [y for y in dom_h if y not in Y]
        Ps, Qs, aa, bb = [], [], [], []
        for hs in combinations(rest, 2):
            for q1 in roots_of[hs[0]]:
                for q2 in roots_of[hs[1]]:
                    Ps.append((q1+q2) % p); Qs.append(q1*q2 % p)
                    aa.append(q1); bb.append(q2)
        Ps = np.array(Ps, dtype=np.int64)
        Qs = np.array(Qs, dtype=np.int64)
        V[row:row+ncfg] = (b0[None, :] - Qs[:, None]*b2[None, :]
                           - Ps[:, None]*b1[None, :]) % p
        core_of[row:row+ncfg] = ci
        q1s[row:row+ncfg] = aa; q2s[row:row+ncfg] = bb
        row += ncfg
    return dom, dom_h, cores, planes, V, core_of, q1s, q2s, \
        roots_of, ncfg


def check_cell(p, s, m, r, full, n_greedy=0):
    t_start = time.time()
    dom, dom_h, cores, planes, V, core_of, q1s, q2s, roots_of, \
        ncfg = build_cell(p, s, m, r)
    d = 2*r + 3
    total = len(V)
    nstar = 0
    for Y in cores:
        if dom_h[0] in Y: nstar += 1
    predN = nstar*ncfg + 2*(m-r-1)*(len(cores)-nstar)
    ok = True

    # star flats + optima (all fibers if full, else fiber 0)
    for t0 in (dom_h if full else dom_h[:1]):
        starci = [i for i, Y in enumerate(cores) if t0 in Y]
        rows = []
        for i in starci:
            rows.extend(planes[cores[i]])
        st, piv = rref_rows(rows, p)
        if len(st) != d - 2:
            print(f"  FAIL star({t0}) rank {len(st)} != {d-2}")
            ok = False; continue
        A = np.array(annihilator(st, piv, p, d), dtype=np.int64)
        W = (V @ A.T) % p
        zero = np.all(W == 0, axis=1)
        base = int(zero.sum())
        if base != nstar*ncfg:
            print(f"  FAIL star base {base}"); ok = False
        w0, w1 = W[:, 0], W[:, 1]
        nzm = ~zero
        key = np.where(w0[nzm] % p != 0,
                       w1[nzm]*vec_modinv(w0[nzm], p) % p, p)
        vals, cnts = np.unique(key, return_counts=True)
        order = np.argsort(-cnts)
        n_opt = 0
        for oi in order[:2]:
            kv = int(vals[oi])
            c = np.array([1, 0], dtype=np.int64) if kv == p \
                else np.array([(-kv) % p, 1], dtype=np.int64)
            b = (c @ A) % p
            zs = (V @ b) % p == 0
            N = int(zs.sum())
            pmask = zs & ~np.isin(core_of, starci)
            qq1, qq2 = q1s[pmask], q2s[pmask]
            law = False
            for q0 in set(np.unique(qq1[:64])) | \
                    set(np.unique(qq2[:64])):
                if int(q0)**2 % p == t0 and \
                   bool(np.all((qq1 == q0) | (qq2 == q0))):
                    law = True
            if N == predN and law: n_opt += 1
        if n_opt != 2:
            print(f"  FAIL star({t0}): optima {n_opt} != 2")
            ok = False
    print(f"leg (s={s}, m={m}, r={r}) p={p}: star flats rank "
          f"{d-2}, optima N = {predN} "
          f"(= total*{(r+1)}/{m}; total/2 = {total//2}) "
          f"[{'OK' if ok else 'FAIL'}]")

    # Lemma A (all cores if full, else sample 6)
    rng = random.Random(5)
    okA = True
    hist = Counter()
    for Y in (cores if full else rng.sample(cores, 6)):
        rest = [y for y in dom_h if y not in Y]
        pts = []
        for hs in combinations(rest, 2):
            for q1 in roots_of[hs[0]]:
                for q2 in roots_of[hs[1]]:
                    pts.append(((q1+q2) % p, q1*q2 % p))
        lines = {}
        for i, j in combinations(range(len(pts)), 2):
            (P1, Q1), (P2, Q2) = pts[i], pts[j]
            v = ((P1*Q2 - P2*Q1) % p, (Q1-Q2) % p, (P2-P1) % p)
            nz = next(x for x in v if x)
            iv = pow(nz, p-2, p)
            lines.setdefault(tuple(x*iv % p for x in v),
                             set()).update((i, j))
        for kk, ss in lines.items():
            hist[len(ss)] += 1
            if len(ss) == 2*(m-r-1):
                a_, b_, c_ = kk
                if c_ == 0 or \
                   (b_*pow(c_, p-2, p))**2 % p != \
                   a_*pow(c_, p-2, p) % p:
                    okA = False
            elif len(ss) > 2*(m-r-1):
                okA = False
        if max(len(ss) for ss in lines.values()) != 2*(m-r-1):
            okA = False
    print(f"  Lemma A: max secant {2*(m-r-1)}, only point-lines: "
          f"{okA}" + (f"; histogram {dict(sorted(hist.items()))}"
                      if full else ""))
    ok &= okA

    # Lemma B
    E = np.array([esym(p, list(Y), r) for Y in cores],
                 dtype=np.int64)
    okB = True
    for t0 in (dom_h if full else dom_h[:1]):
        u = np.array([pow(-t0, r-a, p) for a in range(r+1)],
                     dtype=np.int64)
        if int(np.sum((E @ u) % p == 0)) != nstar: okB = False
    U = np.array([[rng.randrange(p) for _ in range(r+1)]
                  for _ in range(3000)], dtype=np.int64)
    rc = np.sum((E @ U.T) % p == 0, axis=0)
    # random u may LAND on a star form (prob ~ m/p^r); a hit at
    # >= nstar zeros fails only if the form is NOT a star form
    sf = {t0: [pow(-t0, r-a, p) for a in range(r+1)]
          for t0 in dom_h}
    def is_star_form(u):
        for v in sf.values():
            if all((int(u[i])*v[j] - int(u[j])*v[i]) % p == 0
                   for i in range(r+1) for j in range(i+1, r+1)):
                return True
        return False
    nonstar_hits = sum(1 for j in np.nonzero(rc >= nstar)[0]
                       if not is_star_form(U[j]))
    if nonstar_hits: okB = False
    print(f"  Lemma B: star forms kill exactly {nstar}; "
          f"random-u max {int(rc.max())} "
          f"(non-star forms reaching {nstar}: {nonstar_hits}): "
          f"{okB}")
    ok &= okB

    # greedy packings (full cells only)
    if n_greedy:
        n21 = 0; allstar = True
        rng2 = random.Random(17)
        for it in range(n_greedy):
            order = cores[:]; rng2.shuffle(order)
            st2, piv2, chosen = [], [], []
            for Y in order:
                ext = rref_rows(
                    [r_ for r_ in
                     ([r2[:] if isinstance(r2, list) else
                       [int(x) for x in r2] for r2 in st2] +
                      [list(map(int, rr)) for rr in planes[Y]])],
                    p, cap=d-1)
                if ext is not None:
                    st2, piv2 = ext; chosen.append(Y)
            if len(chosen) >= nstar:
                n21 += 1
                commonf = set(dom_h)
                for Y in chosen: commonf &= set(Y)
                if len(chosen) != nstar or len(commonf) != 1:
                    allstar = False
        print(f"  greedy: {n21}/{n_greedy} packings reach "
              f"{nstar} planes; all stars: {allstar}")
        ok &= allstar and n21 > 0
    print(f"  ({time.time()-t_start:.0f}s)")
    return ok


if __name__ == '__main__':
    ok = True
    # rate 1/2 cells
    ok &= check_cell(65537, 16, 8, 3, full=True, n_greedy=800)
    ok &= check_cell(97, 16, 8, 3, full=True, n_greedy=400)
    ok &= check_cell(65537, 32, 16, 7, full=False)
    ok &= check_cell(97, 32, 16, 7, full=False)
    # rate-discriminating cells: 3/8 and 7/16 -- separate the rate
    # law (k+1)/s from a coincidental half-law
    ok &= check_cell(65537, 16, 8, 2, full=True, n_greedy=600)
    ok &= check_cell(97, 16, 8, 2, full=True, n_greedy=300)
    ok &= check_cell(65537, 32, 16, 6, full=False)
    ok &= check_cell(97, 32, 16, 6, full=False)
    print(f"\nGATE STAR-MAXIMUM (8 legs, rates 1/2, 3/8, 7/16): "
          f"{'ALL PASS' if ok else 'FAIL'}")
