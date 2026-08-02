#!/usr/bin/env python3
"""Numerical gate for the band-closure route via joint rung-cut occupancy.

Claim chain under test (odd k; n = s/2, k_e = (k+1)/2, k_o = (k-1)/2):
  (1) per h in Lam_F(w_o|_{A_g}): h owns the k_e-subsets of its witness set;
      they are w_o-consistent (rung cut of the odd code: interpolant on
      k_o+1 = k_e points has vanishing top coefficient), >= C(F,k_e) many,
      disjoint across h  =>  N_g <= |consistent k_e-subsets of A_g| / C(F,k_e)
  (2) a k_e-subset T lies inside A_g for AT MOST ONE g in Lam_F(w_e)
      =>  sum_g numerators aggregate disjointly
  (3) |J_F| <= sum_g N_g <= JOINT / C(F,k_e),
      JOINT = #{T : |T|=k_e, T w_o-consistent, T subset of some A_g}.
Compare against the trivial chain C(n,k_e)/C(F,k_e) and the truth.

V2 PORT (2026-08-02): the chain gated here is desc:occupancy of the
streamlined notes v2 ch. 4 (the parity-free bound at k_odd + 1,
proven at the even-dimension resolution).

M (mutation): a corrupted even word drops the planted g0 below the
F-agreement filter; a corrupted odd word breaks a consistent
k_e-subset's top-dd consistency. Hardened standard.

LIBRARY NOTE (2026-08-02 duplication pass): this gate's ported body
hand-rolls interpolation/evaluation helpers inherited from its
suite-era source; the re-base onto the rs/pencil module (vanish
issue #30) replaces them wholesale, with the current body retained
as the parity mirror at that port.
"""

GATE = {
    "labels": ["desc:occupancy"],
    "notes": "v2 ch.4 sec 4.4 (the occupancy bound)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": [],
    "supersedes": ["suite/s20_band_occupancy_DRAFT.py"],
    "regenerate": "python3 gates/ch4_descent/gate_desc_occupancy.py",
}
import itertools, random
from math import comb

P = 97          # good prime: 97 = 1 (mod 32) => mu_16, mu_8 exist
random.seed(11)

def find_gen(p):
    for g in range(2, p):
        seen, x = set(), 1
        ok = True
        for _ in range(p - 1):
            x = x * g % p
            if x in seen: ok = False; break
            seen.add(x)
        if ok: return g
    raise RuntimeError

GEN = find_gen(P)

def mu(n):
    w = pow(GEN, (P - 1) // n, P)
    pts, x = [], 1
    for _ in range(n):
        pts.append(x)
        x = x * w % P
    assert len(set(pts)) == n and pow(pts[1], n, P) == 1
    return pts

def inv(a): return pow(a, P - 2, P)

def interp(xs, ys):
    """Coefficients (low->high) of the unique poly of deg < len(xs) through the points."""
    d = len(xs)
    # P(x) = prod (x - xi)
    Pc = [1]
    for xi in xs:
        Pc = [ (Pc[j-1] if j > 0 else 0) - xi * (Pc[j] if j < len(Pc) else 0) % P for j in range(len(Pc)+1) ]
        Pc = [c % P for c in Pc]
    out = [0] * d
    for xi, yi in zip(xs, ys):
        # synthetic division P / (x - xi)
        q = [0] * d
        rem = Pc[d]
        for j in range(d - 1, -1, -1):
            q[j] = rem
            rem = (Pc[j] + xi * rem) % P
        denom = 0
        acc = 1
        # q(xi) = prod_{j != i} (xi - xj)
        qv = 0
        for j in range(d - 1, -1, -1):
            qv = (qv * xi + q[j]) % P
        c = yi * inv(qv) % P
        for j in range(d):
            out[j] = (out[j] + c * q[j]) % P
    return tuple(out)

def peval(coeffs, x):
    v = 0
    for c in reversed(coeffs):
        v = (v * x + c) % P
    return v

def top_dd(xs, ys):
    """Leading (deg len-1) coefficient of the interpolant = divided difference."""
    s = 0
    for i, (xi, yi) in enumerate(zip(xs, ys)):
        d = 1
        for j, xj in enumerate(xs):
            if j != i: d = d * (xi - xj) % P
        s = (s + yi * inv(d)) % P
    return s

def rs_list(word, dom, deg, F):
    """All polys of degree < deg agreeing with word on >= F points of dom.
    Returns dict coeffs -> agreement set (frozenset)."""
    out = {}
    for sub in itertools.combinations(range(len(dom)), deg):
        xs = [dom[i] for i in sub]; ys = [word[dom[i]] for i in sub]
        c = interp(xs, ys)
        if c in out: continue
        A = frozenset(x for x in dom if peval(c, x) == word[x])
        if len(A) >= F: out[c] = A
    return out

def run_instance(tag, n, k, F, we, wo, dom, min_Le=0):
    ke, ko = (k + 1) // 2, (k - 1) // 2
    Le = rs_list(we, dom, ke, F)           # g's with agreement sets
    assert len(Le) >= min_Le, f"work counter: even list at {tag}"
    Lo_global = rs_list(wo, dom, ko, F)
    # restricted lists and truth
    Ng, J, inner_max, mmax = {}, set(), 0, 0
    for g, Ag in Le.items():
        m = len(Ag) - F
        mmax = max(mmax, m)
        Alist = sorted(Ag)
        partners = {}
        for sub in itertools.combinations(Alist, ko):
            c = interp(list(sub), [wo[x] for x in sub])
            if c in partners: continue
            agr = sum(1 for x in Alist if peval(c, x) == wo[x])
            if agr >= F: partners[c] = agr
        Ng[g] = len(partners)
        inner_max = max(inner_max, len(partners))
        for h in partners: J.add((g, h))
        # 30e per-g bound check
        assert len(partners) <= comb(F + m, ko) // comb(F, ko) + (1 if comb(F+m,ko) % comb(F,ko) else 0), \
            f"30e per-g bound violated at {tag}"
    # joint occupancy: consistent k_e-subsets covered by some A_g, with disjointness assert
    owner = {}
    for g, Ag in Le.items():
        for T in itertools.combinations(sorted(Ag), ke):
            if T in owner and owner[T] != g:
                raise AssertionError(f"T-disjointness violated at {tag}")
            owner[T] = g
    assert len(owner) == sum(comb(len(Ag), ke) for Ag in Le.values()), \
        f"work counter: owned k_e-subsets at {tag}"
    joint = 0
    consistent_cache = {}
    for T in owner:
        xs = list(T); ys = [wo[x] for x in xs]
        if top_dd(xs, ys) == 0: joint += 1
    # full odd rung cut (for "how much the covered-restriction bites")
    Zo = n_T = 0
    for T in itertools.combinations(dom, ke):
        n_T += 1
        if top_dd(list(T), [wo[x] for x in T]) == 0: Zo += 1
    assert n_T == comb(n, ke), f"work counter: full rung subsets at {tag}"
    truth = len(J)
    sumNg = sum(Ng.values())
    new_bound = joint / comb(F, ke)
    triv = comb(n, ke) / comb(F, ke)
    assert truth <= sumNg + 1e-9
    ok = sumNg <= new_bound + 1e-9
    print(f"{tag:26s} |Le|={len(Le):3d} |Lo|={len(Lo_global):3d} maxm={mmax} inner_max={inner_max} "
          f"|J|={truth:4d} sumNg={sumNg:4d} joint={joint:5d} Zo={Zo:5d} "
          f"new={new_bound:9.1f} triv={triv:9.1f} "
          f"new/|J|={new_bound/max(truth,1):7.1f} triv/|J|={triv/max(truth,1):8.1f} "
          f"chain_ok={ok}")
    return ok

def plant(n, k, F, m, dom):
    """Construct (we, wo) with a planted g0 of surplus ~m and two partners."""
    ke, ko = (k + 1) // 2, (k - 1) // 2
    g0 = tuple(random.randrange(P) for _ in range(ke))
    A = random.sample(dom, F + m)
    we = {}
    for x in dom:
        if x in A: we[x] = peval(g0, x)
        else:
            v = random.randrange(P)
            while v == peval(g0, x): v = random.randrange(P)
            we[x] = v
    # partners: h1, h2 = h1 + q*V on overlap structure
    overlap = F - m if F - m > 0 else 0
    Y1 = A[:F]
    Y2 = A[F - overlap:F - overlap + F] if overlap > 0 else A[F:2*F] if len(A) >= 2*F else A[-F:]
    shared = sorted(set(Y1) & set(Y2))
    h1 = tuple(random.randrange(P) for _ in range(ko))
    V = [1]
    for y in shared:
        V = [(V[j-1] if j > 0 else 0) - y * (V[j] if j < len(V) else 0) for j in range(len(V)+1)]
        V = [c % P for c in V]
    qdeg = ko - len(shared)          # deg q <= ko - 1 - |shared| ; qdeg coeffs
    if qdeg <= 0: return None        # cannot plant two partners here
    q = [random.randrange(P) for _ in range(qdeg)]
    if all(c == 0 for c in q): q[0] = 1
    # h2 = h1 + q*V
    qV = [0] * (len(q) + len(V) - 1)
    for i, a in enumerate(q):
        for j, b in enumerate(V):
            qV[i + j] = (qV[i + j] + a * b) % P
    h2 = tuple((h1[i] if i < len(h1) else 0) + (qV[i] if i < len(qV) else 0) for i in range(max(len(h1), len(qV))))
    h2 = tuple(c % P for c in h2)
    wo = {}
    for x in dom:
        if x in Y1: wo[x] = peval(h1, x)
        elif x in Y2: wo[x] = peval(h2, x)
        elif x in A: wo[x] = random.randrange(P)
        else: wo[x] = random.randrange(P)
    return we, wo

CELLS = [
    (16, 15, [ (8, [2,4,6,7]), (9, [4,5]) ]),      # s=32,k=15: n=16, ke=8, ko=7
    (16, 13, [ (7, [2,5,8]), (8, [4,6]), (9, [4]) ]),  # s=32,k=13
    (8, 7,  [ (4, [2,3]) ]),                        # s=16,k=7:  n=8, ke=4, ko=3
]

def main():
    print(f"p = {P}; planted band instances + random controls")
    print("band = F-ko < m <= n-2F+ke-1 (middle range of surpluses)")
    all_ok = True
    n_planted = n_rand = 0
    m_inst = None
    for n, k, Fms in CELLS:
        dom = mu(n)
        ke, ko = (k+1)//2, (k-1)//2
        for F, ms in Fms:
            lo, hi = F - ko, n - 2*F + ke - 1
            print(f"--- n={n} k={k} (ke={ke},ko={ko}) F={F}: band is {lo} < m <= {hi}")
            for m in ms:
                inst = plant(n, k, F, m, dom)
                if inst is None:
                    print(f"  (m={m}: cannot plant two partners — F-m >= ko)"); continue
                we, wo = inst
                if m_inst is None and n == 8:
                    m_inst = (n, k, F, dict(we), dict(wo), list(dom))
                all_ok &= run_instance(f"n{n} k{k} F{F} planted m={m}", n, k, F, we, wo, dom,
                                       min_Le=1)
                n_planted += 1
            # random controls
            for i in range(2):
                we = {x: random.randrange(P) for x in dom}
                wo = {x: random.randrange(P) for x in dom}
                all_ok &= run_instance(f"n{n} k{k} F{F} random {i}", n, k, F, we, wo, dom)
                n_rand += 1
    assert n_planted == 14, "work counter: planted instances"
    assert n_rand == 12, "work counter: random controls"

    # M: mutation controls (on the captured small planted cell)
    assert m_inst is not None, "M: no small planted instance captured"
    n_, k_, F_, we_, wo_, dom_ = m_inst
    ke_, ko_ = (k_ + 1) // 2, (k_ - 1) // 2
    Le_ = rs_list(we_, dom_, ke_, F_)
    g0, A0 = max(Le_.items(), key=lambda kv: len(kv[1]))
    assert len(A0) > F_, "M setup: planted g0 has surplus"
    we_bad = dict(we_)
    for x in sorted(A0)[: len(A0) - F_ + 1]:
        v = random.randrange(P)
        while v == peval(g0, x): v = random.randrange(P)
        we_bad[x] = v
    agr_bad = sum(1 for x in dom_ if peval(g0, x) == we_bad[x])
    assert agr_bad < F_, "M: corrupted even word keeps g0 in the F-list"
    T0 = next(T for T in itertools.combinations(dom_, ke_)
              if top_dd(list(T), [wo_[x] for x in T]) == 0)
    wo_bad = dict(wo_)
    wo_bad[T0[0]] = (wo_bad[T0[0]] + 1) % P
    assert top_dd(list(T0), [wo_bad[x] for x in T0]) != 0, \
        "M: corrupted odd word keeps T consistent"
    print("  M: mutation controls live (corrupted even word leaves the "
          "F-list; corrupted odd word breaks T-consistency)")
    print("ALL CHAIN INEQUALITIES HOLD" if all_ok else "CHAIN VIOLATION FOUND")

    return 0 if all_ok else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
