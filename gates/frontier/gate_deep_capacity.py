"""Gate: the deep capacity theorem at (16,7), p = 65537, the
pair-allowed/deep extension of the epsilon-cube capacity theorem.

The two twin arrangements.  The 2,240 stratum-kod collision
functionals admit two groupings by a 3-subset of fibers: by missed set
(the census family, phi_vec of the order-3 ledger) and by core (the
vote family, Phi^v_{C,x1,x2}(w) = (w-q_C)(x1)V_C(x2) -
(w-q_C)(x2)V_C(x1), whose vanishing = the vote-map collisions that
d_b consumes).  The two families are projectively disjoint point sets
in the 9-dim syndrome dual, not related by any domain automorphism
x -> a x^{+-1}, yet combinatorially isomorphic: identical per-group
rank (3), identical per-group line profile (10 eight-lines, 5
four-lines, 2 three-lines), identical kill-cascade census, identical
farness ladder, the same eight extremal 7-triple-systems, and
identical flip-word profile.  Each family is rank 9 under the
opposite grouping.

The polarity law (census family, proven; 3-line algebra).  Per
window Y: Phi_{Y,q1,q2}(b) = alpha - (q1 q2) beta - (q1+q2) gamma
with alpha = Lam_o(E_Y), beta = Lam_o(zE_Y), gamma = Lam_e(E_Y);
vanishing pairs = conjugate pairs of the binary quadratic
A_Y(b) = [[-beta, -gamma], [-gamma, alpha]] (a trace-zero Moebius
involution).  Rank 1 with kernel at a window point = the 8-lines
(the point-divisor/star mechanism one level down); rank 2 = an
involution matching, capped at 4 pairs (no cross-fiber 5-matching
admits a rank-<=2 system: finite check over all 56 windows, 0 hits).
Per-group spectrum: {0,1,2,3,4} u {8} u {40}.

The kill cascade and farness ladder (finite certificates).  Two
pencil-mate planes (groups sharing 2 fibers, rank 5) force the whole
6-pencil: 240 vanishings at t_max = 12 (excluded from the band).
Non-pencil triple closures realize J planes killed for J in
{3,4,5,7,8,9,10,21}; J >= 8 forces t_max >= 12; J = 21 = the
windows through one fiber, killed by the divisor-star syndromes at
N = 21*40 + 35*8 = 1,120, t_max = 14: the star-maximum extremizers
are the unrestricted lattice top of this arrangement too (one
species, fourth role).

The deep capacity theorem (both families).  For every word with
t_max <= 10 (delta >= 3/8: the band), the total distinct-fiber
collision count N(b) <= 280 = 7 x 40, attained exactly on eight
frozen syndromes (rank-8 perps, 1-dim): the eight 7-triple-systems
on the 8 fibers (each pair of fibers at most once, partial Steiner
systems).  Completeness swept: on all sampled 3-dim perps every
concurrency point with N >= 281 has t_max >= 12.  Flip word: N = 192
(2 planes + 16 saturated matchings + 24 doubles) in both families,
per-core histogram {0:6, 2:18, 4:20, 6:10, 8:2}.

Calibration.  The flip-word count 192 = direct decoder-side vote
tally (192).  Planted-collision control: the two families are
projectively disjoint (no census functional is proportional to a
vote functional, checked over all 2,240 x 2,240), so a generic point
on a planted vote collision activates no census functional and vice
versa; the gate plants one collision in each family and prints the
cross-family activation count (0 except with probability ~ 2240/p).
The twin isomorphism is combinatorial, not an index bijection.

Method.  Ranks, line profiles and the matching cap are checked over
all 56 groups; t_max is computed by vanish.list_decode (largest
agreement threshold with a nonempty list).
"""

GATE = {
    "labels": ["cons:spectrum", "splice:deep-capacity"],
    "notes": "deep capacity: polarity law, spectrum {0..4,8,40}, "
             "kill cascade + farness ladder, far top 280 = eight "
             "7-triple-systems, twin arrangements census/vote",
    "status": "FRONTIER",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": [],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_deep_capacity.py",
}

from itertools import combinations
from collections import Counter
import random
import numpy as np
import vanish

p = 65537
s_, k_ = 16, 7
n, kod, kev = 8, 3, 4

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
        for i in range(upto, 0, -1): e[i] = (e[i]+x*e[i-1]) % p
    return e

dom = subgroup(p, s_)
dom_h = subgroup(p, n)
fib = lambda x: x*x % p
inv = lambda x: pow(x, p-2, p)
roots = {y: [x for x in dom if fib(x) == y] for y in dom_h}
windows = list(combinations(dom_h, 3))

checks = []
def check(msg, ok):
    checks.append(ok)
    print(("  PASS  " if ok else "  FAIL  ") + msg, flush=True)

def rank_rows(rows):
    M = [list(r) for r in rows]
    m_, c = len(M), len(M[0]); rk = 0
    for col in range(c):
        piv = next((i for i in range(rk, m_) if M[i][col] % p), None)
        if piv is None: continue
        M[rk], M[piv] = M[piv], M[rk]
        iv = inv(M[rk][col])
        M[rk] = [v*iv % p for v in M[rk]]
        for i in range(m_):
            if i != rk and M[i][col] % p:
                M[i] = [(a-M[i][col]*b) % p
                        for a, b in zip(M[i], M[rk])]
        rk += 1
    return rk

# ---------- syndrome machinery ----------
D = {y: 1 for y in dom_h}
for y in dom_h:
    for y2 in dom_h:
        if y2 != y: D[y] = D[y]*(y-y2) % p
half = inv(2)

def syndrome(w):
    ev, od = {}, {}
    for y in dom_h:
        x = roots[y][0]; xm = (-x) % p
        ev[y] = (w[x]+w[xm])*half % p
        od[y] = (w[x]-w[xm])*half % p * inv(x) % p
    bo = [sum(od[y]*pow(y, a, p)*inv(D[y]) for y in dom_h) % p
          for a in range(n-kod)]
    be = [sum(ev[y]*pow(y, a, p)*inv(D[y]) for y in dom_h) % p
          for a in range(n-kev)]
    return bo+be

_dsyn = {x: None for x in dom}
for x in dom:
    w = {xx: 0 for xx in dom}; w[x] = 1
    _dsyn[x] = syndrome(w)

def word_from_b(bb):
    Mx = [[_dsyn[dom[j]][i] for j in range(16)]+[bb[i]]
          for i in range(9)]
    rk = 0; piv = []
    for col in range(16):
        pr = next((i for i in range(rk, 9) if Mx[i][col] % p), None)
        if pr is None: continue
        Mx[rk], Mx[pr] = Mx[pr], Mx[rk]
        iv = inv(Mx[rk][col])
        Mx[rk] = [v*iv % p for v in Mx[rk]]
        for i in range(9):
            if i != rk and Mx[i][col] % p:
                f = Mx[i][col]
                Mx[i] = [(a-f*b) % p for a, b in zip(Mx[i], Mx[rk])]
        piv.append(col); rk += 1
    ww = [0]*16
    for r, c in enumerate(piv): ww[c] = Mx[r][16]
    return {dom[i]: ww[i] for i in range(16)}

def t_max(w, cap=16):
    """Largest agreement of a degree-<k_ codeword with w, by
    vanish.list_decode: the largest threshold t <= cap with a nonempty
    list (the list at t is exactly the codewords agreeing >= t, so the
    first nonempty level is the maximum agreement).  Returns cap if
    the list at cap is nonempty (the callers only compare against
    values below cap)."""
    vals = [int(w[x]) % p for x in dom]
    for t in range(min(cap, s_), k_ - 1, -1):
        L = vanish.list_decode(p, dom, k_, vals, t)
        if len(L):
            return max(sum(1 for a, b_ in zip(vals, c) if a == int(b_))
                       for c in L) if t < cap else cap
    return 0

# ---------- census family ----------
def abg_vecs(Y):
    e = esym(p, list(Y), kod)
    al = [0]*9; be = [0]*9; ga = [0]*9
    for a in range(4):
        al[a] = e[a]; be[a+1] = e[a]; ga[5+a] = e[a]
    return al, be, ga

ABG = [abg_vecs(Y) for Y in windows]
WPTS = []
for Y in windows:
    five = [y for y in dom_h if y not in Y]
    WPTS.append([(-x) % p for y in five for x in roots[y]])

def census_group(i):
    al, be, ga = ABG[i]
    pts = WPTS[i]
    out = []
    for a in range(10):
        for b2 in range(a+1, 10):
            q1, q2 = pts[a], pts[b2]
            if fib(q1) == fib(q2): continue
            out.append([(al[t]-q1*q2 % p*be[t]-(q1+q2)*ga[t]) % p
                        for t in range(9)])
    return out

CFAM = {i: census_group(i) for i in range(56)}

# ---------- vote family ----------
def vote_group_build():
    """returns dict: group index (by missed 3-set, aligned with the
    census window order) -> list of 9-dim covectors; plus per-core
    lists."""
    bygroup = {frozenset(Y): [] for Y in windows}
    bycore = {}
    for C in combinations(dom_h, 3):
        cpts = []
        for y in C:
            xx = roots[y][0]; cpts += [xx, (-xx) % p]
        wts = []
        for i2, xi in enumerate(cpts):
            den = 1
            for j2, xj in enumerate(cpts):
                if j2 != i2: den = den*(xi-xj) % p
            wts.append(inv(den))
        def Vc(x):
            V = 1
            for u in C: V = V*(x*x-u) % p
            return V
        freeC = [y for y in dom_h if y not in C]
        for hs in combinations(freeC, 2):
            ms = frozenset(dom_h)-set(C)-set(hs)
            for x1 in roots[hs[0]]:
                for x2 in roots[hs[1]]:
                    coef = {xx: 0 for xx in dom}
                    coef[x1] = (coef[x1]+Vc(x2)) % p
                    coef[x2] = (coef[x2]-Vc(x1)) % p
                    for i2, xi in enumerate(cpts):
                        n1, n2 = 1, 1
                        for xj in cpts:
                            if xj != xi:
                                n1 = n1*(x1-xj) % p
                                n2 = n2*(x2-xj) % p
                        coef[xi] = (coef[xi]-n1*wts[i2] % p*Vc(x2)
                                    + n2*wts[i2] % p*Vc(x1)) % p
                    # syndrome covector: solve vec.b = F(w) via the
                    # delta decomposition F(w) = sum coef[x] w(x);
                    # represent F in the 9-dim dual by solving
                    # against the delta syndromes (F kills the code)
                    vec = _covector_from_coef(coef)
                    bygroup[ms].append(vec)
                    bycore.setdefault(frozenset(C), []).append(vec)
    return bygroup, bycore

# covector extraction: fixed set of 9 words with independent
# syndromes; F is represented by its value row, converted through the
# inverse Gram once.
random.seed(61)
_bw = []; _bs = []
while len(_bw) < 9:
    w = {x: random.randrange(p) for x in dom}
    bsx = syndrome(w)
    if rank_rows(_bs+[bsx]) == len(_bs)+1:
        _bw.append(w); _bs.append(bsx)
# inverse of the 9x9 syndrome matrix (rows = _bs)
_M = [row[:]+[1 if i == j else 0 for j in range(9)]
      for i, row in enumerate(_bs)]
rk = 0
for col in range(9):
    pr = next(i for i in range(rk, 9) if _M[i][col] % p)
    _M[rk], _M[pr] = _M[pr], _M[rk]
    iv = inv(_M[rk][col])
    _M[rk] = [v*iv % p for v in _M[rk]]
    for i in range(9):
        if i != rk and _M[i][col] % p:
            f = _M[i][col]
            _M[i] = [(a-f*b) % p for a, b in zip(_M[i], _M[rk])]
    rk += 1
_SINV = [row[9:] for row in _M]   # syndrome-matrix inverse

def _covector_from_coef(coef):
    vals = [sum(coef[x]*w[x] for x in dom) % p for w in _bw]
    # solve S . vec = vals  =>  vec = S^{-1} vals
    return [sum(_SINV[c][i]*vals[i] for i in range(9)) % p
            for c in range(9)]

VFAM_G, VFAM_C = vote_group_build()
# align vote groups to the census window order
VFAM = {i: VFAM_G[frozenset(windows[i])] for i in range(56)}

# ================= leg 1: polarity + ranks =================
random.seed(11)
b = [random.randrange(p) for _ in range(9)]
ok = True
for i in [0, 17, 42]:
    Y = windows[i]
    al, be, ga = ABG[i]
    A_ = sum(a*x for a, x in zip(al, b)) % p
    B_ = sum(a*x for a, x in zip(be, b)) % p
    G_ = sum(a*x for a, x in zip(ga, b)) % p
    pts = WPTS[i]
    kk = 0
    for a in range(10):
        for b2 in range(a+1, 10):
            q1, q2 = pts[a], pts[b2]
            if fib(q1) == fib(q2): continue
            lhs = sum(u*v for u, v in zip(CFAM[i][kk], b)) % p
            rhs = (A_-q1*q2 % p*B_-(q1+q2)*G_) % p
            if lhs != rhs: ok = False
            kk += 1
check("polarity law Phi = alpha - Q beta - P gamma (3 windows, "
      "random b)", ok)

rc = set(rank_rows(CFAM[i]) for i in range(56))
rv = set(rank_rows(VFAM[i]) for i in range(56))
rvC = set(rank_rows(VFAM_C[frozenset(Y)]) for Y in windows)
check(f"per-group rank 3 both families, all 56 groups (census {rc}, "
      f"vote {rv}); vote per-core rank {rvC} = 9",
      rc == {3} and rv == {3} and rvC == {9})

# ================= leg 2: line spectrum + matching cap ==========
def normalize3(vec):
    for c in range(3):
        if vec[c] % p:
            iv = inv(vec[c])
            return tuple(v*iv % p for v in vec)
    return None

def group_line_profile(vecs):
    bas = []
    for v in vecs:
        if rank_rows(bas+[v]) > len(bas): bas.append(v)
    coords = []
    for v in vecs:
        M = [[bas[0][i], bas[1][i], bas[2][i], v[i]]
             for i in range(9)]
        rk = 0
        for col in range(3):
            pr = next(i for i in range(rk, 9) if M[i][col] % p)
            M[rk], M[pr] = M[pr], M[rk]
            iv = inv(M[rk][col])
            M[rk] = [u*iv % p for u in M[rk]]
            for i in range(9):
                if i != rk and M[i][col] % p:
                    f = M[i][col]
                    M[i] = [(a-f*b) % p for a, b in zip(M[i], M[rk])]
            rk += 1
        coords.append(normalize3([M[0][3], M[1][3], M[2][3]]))
    seen = {}
    NN = len(coords)
    for a in range(NN):
        for b2 in range(a+1, NN):
            u, v = coords[a], coords[b2]
            ln = normalize3([(u[1]*v[2]-u[2]*v[1]) % p,
                             (u[2]*v[0]-u[0]*v[2]) % p,
                             (u[0]*v[1]-u[1]*v[0]) % p])
            seen.setdefault(ln, set()).update((a, b2))
    return Counter(len(v) for v in seen.values() if len(v) >= 3)

ok_lp = True
for i in range(56):
    pc = group_line_profile(CFAM[i])
    pv = group_line_profile(VFAM[i])
    if dict(pc) != dict(pv):
        ok_lp = False
    if pc[8] != 10 or any(sz > 4 for sz in pc if sz != 8):
        ok_lp = False
check("per-group line profile: exactly 10 eight-lines, short lines "
      "<= 4, census == vote per aligned group (all 56 groups)", ok_lp)

def five_matchings(i):
    pts = WPTS[i]
    fibs = {q: fib(q) for q in pts}
    def rec(rem):
        if not rem:
            yield []
            return
        a = rem[0]
        for j in range(1, len(rem)):
            bpt = rem[j]
            if fibs[a] == fibs[bpt]: continue
            for m_ in rec([x for x in rem[1:] if x != bpt]):
                yield [(a, bpt)]+m_
    cnt = 0
    for m_ in rec(pts):
        rows = [[1, (-(q1*q2)) % p, (-(q1+q2)) % p]
                for (q1, q2) in m_]
        if rank_rows(rows) <= 2: cnt += 1
    return cnt

tot5 = sum(five_matchings(i) for i in range(56))
check("matching cap: no rank-<=2 cross-fiber 5-matching (all 56 "
      "windows)", tot5 == 0)

# ================= leg 3: kill cascade + ladder =================
def perp_sample(covs):
    rows = [list(c) for c in covs]
    m_ = len(rows); rk = 0; piv = []
    Mx = [r[:] for r in rows]
    for col in range(9):
        pr = next((i for i in range(rk, m_) if Mx[i][col] % p), None)
        if pr is None: continue
        Mx[rk], Mx[pr] = Mx[pr], Mx[rk]
        iv = inv(Mx[rk][col])
        Mx[rk] = [v*iv % p for v in Mx[rk]]
        for i in range(m_):
            if i != rk and Mx[i][col] % p:
                f = Mx[i][col]
                Mx[i] = [(a-f*b) % p for a, b in zip(Mx[i], Mx[rk])]
        piv.append(col); rk += 1
    free = [c for c in range(9) if c not in piv]
    bb = [0]*9
    for c in free: bb[c] = random.randrange(p)
    for r in range(rk-1, -1, -1):
        c = piv[r]
        bb[c] = (-sum(Mx[r][c2]*bb[c2] for c2 in range(c+1, 9))) % p
    return bb

# planted-collision control: projective disjointness of the families
def _proj(vec):
    for c in range(9):
        if vec[c] % p:
            iv = inv(vec[c])
            return tuple(v*iv % p for v in vec)
    return None
CSET = {_proj(v) for i in range(56) for v in CFAM[i]}
VSET = {_proj(v) for i in range(56) for v in VFAM[i]}
random.seed(23)
bC = perp_sample([CFAM[5][3]])      # planted census collision
bV = perp_sample([VFAM[5][3]])      # planted vote collision
xC = sum(1 for i in range(56) for v in VFAM[i]
         if sum(u*x for u, x in zip(v, bC)) % p == 0)
xV = sum(1 for i in range(56) for v in CFAM[i]
         if sum(u*x for u, x in zip(v, bV)) % p == 0)
check(f"planted-collision control: families projectively disjoint "
      f"({len(CSET)} census, {len(VSET)} vote points, 0 shared); "
      f"cross-family activations at planted points: census->vote {xC}, "
      f"vote->census {xV} (measured)",
      len(CSET) == 2240 and len(VSET) == 2240 and not (CSET & VSET))

def gbasis(fam, i):
    bas = []
    for v in fam[i]:
        if rank_rows(bas+[v]) > len(bas): bas.append(v)
    return bas

def cascade_census(fam):
    GB = {i: gbasis(fam, i) for i in range(56)}
    cls = Counter()
    reps = {}
    for T in combinations(range(56), 3):
        Ys = [windows[i] for i in T]
        if any(len(set(Ys[a]) & set(Ys[b2])) == 2
               for a in range(3) for b2 in range(a+1, 3)):
            continue
        covs = GB[T[0]]+GB[T[1]]+GB[T[2]]
        r = rank_rows(covs)
        if r > 8: continue
        bb = perp_sample(covs)
        if not any(bb): continue
        J = sum(1 for i in range(56)
                if all(sum(u*v for u, v in zip(vec, bb)) % p == 0
                       for vec in GB[i]))
        cls[(J, r)] += 1
        if (J, r) not in reps: reps[(J, r)] = bb
    return cls, reps, GB

random.seed(41)
EXPECT = {(3, 6): 80, (3, 8): 3904, (4, 8): 2160, (5, 8): 1672,
          (7, 8): 240, (8, 8): 480, (9, 8): 512, (10, 8): 272,
          (21, 7): 760}
clsC, repC, GBC = cascade_census(CFAM)
clsV, repV, GBV = cascade_census(VFAM)
check(f"kill-cascade census identical in both families and equals "
      f"the reference table", dict(clsC) == EXPECT
      and dict(clsV) == EXPECT)

def Nb_fam(fam, bb):
    return sum(1 for i in range(56) for vec in fam[i]
               if sum(u*v for u, v in zip(vec, bb)) % p == 0)

lad = {}
for key, want_t in [((5, 8), 10), ((7, 8), 10), ((8, 8), 12),
                    ((21, 7), 14)]:
    bb = repV[key]
    lad[key] = (Nb_fam(VFAM, bb), t_max(word_from_b(bb), cap=15))
check(f"farness ladder (vote family): J=5:(200,10), J=7:(280,10), "
      f"J=8:(320,12), J=21:(840,14); got {lad}",
      lad == {(5, 8): (200, 10), (7, 8): (280, 10),
              (8, 8): (320, 12), (21, 7): (840, 14)})

# pencil closure
g0 = 0
g1 = next(i for i in range(1, 56)
          if len(set(windows[0]) & set(windows[i])) == 2)
covs = GBV[g0]+GBV[g1]
bb = perp_sample(covs)
J = sum(1 for i in range(56)
        if all(sum(u*v for u, v in zip(vec, bb)) % p == 0
               for vec in GBV[i]))
check(f"pencil closure: two pencil-mates force the 6-pencil "
      f"(rank {rank_rows(covs)}, J = {J}, N = {Nb_fam(VFAM, bb)}, "
      f"t = {t_max(word_from_b(bb), cap=13)})",
      rank_rows(covs) == 5 and J == 6
      and Nb_fam(VFAM, bb) == 240)

# ================= leg 4: J=7 anatomy =================
seen7 = {}
for T in combinations(range(56), 3):
    Ys = [windows[i] for i in T]
    if any(len(set(Ys[a]) & set(Ys[b2])) == 2
           for a in range(3) for b2 in range(a+1, 3)):
        continue
    covs = GBV[T[0]]+GBV[T[1]]+GBV[T[2]]
    if rank_rows(covs) != 8: continue
    bb = perp_sample(covs)
    if not any(bb): continue
    kg = frozenset(i for i in range(56)
                   if all(sum(u*v for u, v in zip(vec, bb)) % p == 0
                          for vec in GBV[i]))
    if len(kg) == 7 and kg not in seen7:
        seen7[kg] = bb
    if len(seen7) == 8: break
ok7 = len(seen7) == 8
pairs_once = True
res7 = []
for kg, bb in seen7.items():
    prcnt = Counter()
    for i in kg:
        for pr in combinations(sorted(dom_h.index(y)
                                      for y in windows[i]), 2):
            prcnt[pr] += 1
    if prcnt and max(prcnt.values()) > 1: pairs_once = False
    res7.append((Nb_fam(VFAM, bb), t_max(word_from_b(bb), cap=11)))
check(f"J=7 anatomy: 8 kill-sets, partial Steiner (every fiber pair "
      f"<= once), all N = 280 at t_max = 10; got {sorted(set(res7))}",
      ok7 and pairs_once and set(res7) == {(280, 10)})

# ================= leg 5: flip word =================
wf = {}
for x in dom:
    wf[x] = (pow(x, 7, p)+pow(x, 15, p)) % p
wf[1 % p] = (-wf[1 % p]) % p
wf[p-1] = (-wf[p-1]) % p
bf = syndrome(wf)
NC = Nb_fam(CFAM, bf); NV = Nb_fam(VFAM, bf)
hgV = Counter(); hcV = Counter()
for i in range(56):
    hgV[sum(1 for vec in VFAM[i]
            if sum(u*v for u, v in zip(vec, bf)) % p == 0)] += 1
for C, vecs in VFAM_C.items():
    hcV[sum(1 for vec in vecs
            if sum(u*v for u, v in zip(vec, bf)) % p == 0)] += 1
check(f"flip word: N = 192 in both families; vote per-group "
      f"{dict(sorted(hgV.items()))} = {{0:14, 2:24, 4:16, 40:2}}; "
      f"per-core {dict(sorted(hcV.items()))}",
      NC == 192 and NV == 192
      and dict(hgV) == {0: 14, 2: 24, 4: 16, 40: 2}
      and dict(hcV) == {0: 6, 2: 18, 4: 20, 6: 10, 8: 2}
      and t_max(wf, cap=11) == 10)

# ================= leg 6: completeness spot-sweep =================
FVC = np.array([vec for i in range(56) for vec in CFAM[i]],
               dtype=np.int64)

def perp_basis(covs):
    rows = [list(c) for c in covs]
    m_ = len(rows); rk = 0; piv = []
    Mx = [r[:] for r in rows]
    for col in range(9):
        pr = next((i for i in range(rk, m_) if Mx[i][col] % p), None)
        if pr is None: continue
        Mx[rk], Mx[pr] = Mx[pr], Mx[rk]
        iv = inv(Mx[rk][col])
        Mx[rk] = [v*iv % p for v in Mx[rk]]
        for i in range(m_):
            if i != rk and Mx[i][col] % p:
                f = Mx[i][col]
                Mx[i] = [(a-f*b) % p for a, b in zip(Mx[i], Mx[rk])]
        piv.append(col); rk += 1
    free = [c for c in range(9) if c not in piv]
    basis = []
    for fc in free:
        bb = [0]*9; bb[fc] = 1
        for r in range(rk-1, -1, -1):
            bb[piv[r]] = (-Mx[r][fc]) % p
        basis.append(bb)
    return basis

def sweep(basis3):
    B = np.array(basis3, dtype=np.int64)
    R = (FVC @ B.T) % p
    nz = np.any(R != 0, axis=1)
    zc = int((~nz).sum())
    norm = Counter()
    for row in R[nz]:
        norm[normalize3([int(v) for v in row])] += 1
    distinct = list(norm.items())
    L = np.array([d[0] for d in distinct], dtype=np.int64)
    M_ = np.array([d[1] for d in distinct], dtype=np.int64)
    pts = set()
    nd = len(distinct)
    for a in range(nd):
        u = distinct[a][0]
        cr = np.stack([(u[1]*L[:, 2]-u[2]*L[:, 1]) % p,
                       (u[2]*L[:, 0]-u[0]*L[:, 2]) % p,
                       (u[0]*L[:, 1]-u[1]*L[:, 0]) % p], axis=1)
        for b2 in range(a+1, nd):
            pt = tuple(int(v) for v in cr[b2])
            if pt != (0, 0, 0):
                pts.add(normalize3(list(pt)))
    P_ = np.array(list(pts), dtype=np.int64)
    conc = (((P_ @ L.T) % p == 0)*M_[None, :]).sum(axis=1)
    farhits = []
    for i in np.nonzero(zc+conc >= 281)[0]:
        pt = P_[i]
        bb = [int(sum(int(pt[t])*B[t][c] for t in range(3)) % p)
              for c in range(9)]
        tm = t_max(word_from_b(bb), cap=11)
        if tm <= 10:
            farhits.append((int(zc+conc[i]), tm))
    return farhits

random.seed(71)
fh = []
j0 = next(j for j in range(1, 56)
          if len(set(windows[0]) & set(windows[j])) == 0)
j1 = next(j for j in range(1, 56)
          if len(set(windows[0]) & set(windows[j])) == 1)
for j in (j0, j1):
    covs = list(ABG[0])+list(ABG[j])
    fh += sweep(perp_basis(covs))
check(f"completeness spot-sweep: no band-far point with N >= 281 on "
      f"sampled 3-dim perps (far hits: {fh})", fh == [])

print(("\nALL PASS" if all(checks) else "\nFAILURES")
      + f" ({len(checks)} checks)")
import sys
sys.exit(0 if all(checks) else 1)
