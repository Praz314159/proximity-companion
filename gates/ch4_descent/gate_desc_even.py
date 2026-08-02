#!/usr/bin/env python3
"""Numerical gate for the EVEN-DIMENSION reroute (exact-pinning cores).

Even k': kev = kod = k'/2.  Claims under test (blackboard sketch):
  (1) PINNING: any codeword agreeing with w on both points of every fiber
      above a core Y (|Y| = kod) EQUALS f_Y := g_Y(x^2) + x h_Y(x^2),
      g_Y/h_Y the interpolants of w_even|_Y, w_odd|_Y.
  (2) CHARGE: #{f in Lam_t : pairs(f) = l} <= M(t)/C(l,kod) for l >= kod,
      M(t) := #{cores Y : |A_{f_Y}| >= t}.
  (3) IDENTITY (even form): the top stratum (r' = k'+1 odd: kod pairs + ONE
      singleton) satisfies, subset by subset,
      D_S(w) = 0  <=>  f_{Y(S)} agrees with w at the singleton;
      hence Z^(kod)(b) = sum_Y |{x available : f_Y(x) = w(x)}|.
  (4) COUNT STRUCTURE: 7-subsets with exactly kod pairs <-> (Y, x) pairs.
  M (mutation): a corrupted channel value on a planted core breaks
      PINNING; the resulting stale core codeword is caught
      subset-by-subset by the IDENTITY predicate.

Hardened standard.

V2 PORT (2026-08-02): the four claims are desc:evenpencil (PINNING),
desc:corecharge (CHARGE), and desc:evenstratum (IDENTITY + COUNT
STRUCTURE) of the streamlined notes v2 ch. 4.

LIBRARY NOTE (2026-08-02 duplication pass): this gate's ported body
hand-rolls interpolation/evaluation helpers inherited from its
suite-era source; the re-base onto the rs/pencil module (vanish
issue #30) replaces them wholesale, with the current body retained
as the parity mirror at that port.
"""

GATE = {
    "labels": ["desc:evenpencil", "desc:corecharge", "desc:evenstratum"],
    "notes": "v2 ch.4 sec 4.5 (the even case)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": [],
    "supersedes": ["suite/s21_even_core_DRAFT.py"],
    "regenerate": "python3 gates/ch4_descent/gate_desc_even.py",
}
import itertools, random
from math import comb

P = 97
random.seed(23)

def find_gen(p):
    for g in range(2, p):
        x, seen, ok = 1, set(), True
        for _ in range(p - 1):
            x = x * g % p
            if x in seen: ok = False; break
            seen.add(x)
        if ok: return g
GEN = find_gen(P)

def mu(m):
    w = pow(GEN, (P - 1) // m, P)
    pts, x = [], 1
    for _ in range(m):
        pts.append(x); x = x * w % P
    assert len(set(pts)) == m
    return pts

def inv(a): return pow(a, P - 2, P)

def interp(xs, ys):
    d = len(xs)
    Pc = [1]
    for xi in xs:
        Pc = [((Pc[j-1] if j > 0 else 0) - xi * (Pc[j] if j < len(Pc) else 0)) % P
              for j in range(len(Pc) + 1)]
    out = [0] * d
    for xi, yi in zip(xs, ys):
        q, rem = [0] * d, Pc[d]
        for j in range(d - 1, -1, -1):
            q[j] = rem
            rem = (Pc[j] + xi * rem) % P
        qv = 0
        for j in range(d - 1, -1, -1):
            qv = (qv * xi + q[j]) % P
        c = yi * inv(qv) % P
        for j in range(d):
            out[j] = (out[j] + c * q[j]) % P
    return tuple(out)

def peval(c, x):
    v = 0
    for a in reversed(c): v = (v * x + a) % P
    return v

def top_dd(xs, ys):
    s = 0
    for i, (xi, yi) in enumerate(zip(xs, ys)):
        d = 1
        for j, xj in enumerate(xs):
            if j != i: d = d * (xi - xj) % P
        s = (s + yi * inv(d)) % P
    return s

def channel_words(w, domS):
    """w on mu_S -> (wev, wod) on mu_n via w(x) = wev(x^2) + x wod(x^2)."""
    wev, wod = {}, {}
    seen = set()
    for x in domS:
        y = x * x % P
        if y in seen: continue
        seen.add(y)
        xn = (P - x) % P
        a = (w[x] + w[xn]) * inv(2) % P
        b = (w[x] - w[xn]) * inv(2 * x % P) % P
        wev[y], wod[y] = a, b
    return wev, wod

def f_core(Y, wev, wod):
    """The pinned codeword f_Y as a function x -> value (via its halves)."""
    gY = interp(list(Y), [wev[y] for y in Y])   # deg <= kod-1
    hY = interp(list(Y), [wod[y] for y in Y])
    return lambda x: (peval(gY, x * x % P) + x * peval(hY, x * x % P)) % P

def pairs_and_fibers(A):
    Y = set()
    for x in A:
        if (P - x) % P in A: Y.add(x * x % P)
    return Y

def run_cell16(w, tag, tvals):
    S, kp = 16, 6
    n, kod = 8, 3
    domS, domn = mu(S), mu(n)
    rp = kp + 1
    wev, wod = channel_words(w, domS)
    # list members via k'-subset interpolation
    members = {}
    n_sub = 0
    for sub in itertools.combinations(domS, kp):
        n_sub += 1
        c = interp(list(sub), [w[x] for x in sub])
        if c in members: continue
        A = frozenset(x for x in domS if peval(c, x) == w[x])
        members[c] = A
    assert n_sub == comb(S, kp), f"work counter: k'-subsets {tag}"
    # cores and pinned codewords
    cores = list(itertools.combinations(sorted(domn), kod))
    assert len(cores) == comb(n, kod), f"work counter: cores {tag}"
    fY = {Y: f_core(Y, wev, wod) for Y in cores}
    agrY = {Y: sum(1 for x in domS if fY[Y](x) == w[x]) for Y in cores}
    # (1) PINNING: every member with pairs >= kod equals f_Y on all contained cores
    pin_checked = 0
    for c, A in members.items():
        if len(A) < rp: continue
        Yf = pairs_and_fibers(A)
        for Y in itertools.combinations(sorted(Yf), kod):
            for x in domS:
                assert peval(c, x) == fY[Y](x), f"PINNING FAILED {tag}"
            pin_checked += 1
    # (3)+(4) IDENTITY subset-by-subset over all r'-subsets with exactly kod pairs
    n_top, n_cut, n_rhs, structure = 0, 0, 0, 0
    n_rsub = 0
    for sub in itertools.combinations(domS, rp):
        n_rsub += 1
        A = set(sub)
        Y = pairs_and_fibers(A)
        npairs = len(Y)
        if npairs != kod: continue
        n_top += 1
        sing = [x for x in sub if (P - x) % P not in A]
        assert len(sing) == 1
        x = sing[0]
        Yt = tuple(sorted(Y))
        lhs = (top_dd(list(sub), [w[q] for q in sub]) == 0)     # S in cut
        rhs = (fY[Yt](x) == w[x])                                # f_Y agrees at x
        assert lhs == rhs, f"IDENTITY FAILED {tag} at S={sub}"
        n_cut += lhs
    # available = x^2 not in Y
    rhs_total = 0
    for Y in cores:
        Yset = set(Y)
        rhs_total += sum(1 for x in domS if x * x % P not in Yset and fY[Y](x) == w[x])
    assert n_rsub == comb(S, rp), f"work counter: r'-subsets {tag}"
    assert n_top == comb(n, kod) * (S - 2 * kod), "COUNT STRUCTURE FAILED"
    assert n_cut == rhs_total, f"IDENTITY TOTALS FAILED {tag}: {n_cut} vs {rhs_total}"
    # (2) CHARGE per threshold
    lines = []
    for t in tvals:
        Lam = {c: A for c, A in members.items() if len(A) >= t}
        classes = {}
        for c, A in Lam.items():
            l = len(pairs_and_fibers(A))
            classes[l] = classes.get(l, 0) + 1
        M = sum(1 for Y in cores if agrY[Y] >= t)
        ok = True
        for l, cnt in classes.items():
            if l >= kod:
                ok &= cnt <= M / comb(l, kod) + 1e-9
        assert ok, f"CHARGE FAILED {tag} t={t}: classes={classes} M={M}"
        lines.append(f"  t={t}: |Lam|={len(Lam)} classes={dict(sorted(classes.items()))} "
                     f"M(t)={M} charge_ok={ok}")
    print(f"{tag}: members={len(members)} pin_checks={pin_checked} "
          f"top_stratum={n_top} in_cut={n_cut} = rhs_total={rhs_total}  IDENTITY OK")
    for ln in lines: print(ln)

def run_cell32(w, planted_f0, tag, t):
    S, kp = 32, 14
    n, kod = 16, 7
    domS, domn = mu(S), mu(n)
    rp = kp + 1
    wev, wod = channel_words(w, domS)
    # (1) pinning on the planted member's cores
    A0 = frozenset(x for x in domS if peval(planted_f0, x) == w[x])
    Y0 = sorted(pairs_and_fibers(A0))
    pin_checked = 0
    for Y in itertools.combinations(Y0, kod):
        f = f_core(Y, wev, wod)
        for x in domS:
            assert f(x) == peval(planted_f0, x), f"PINNING FAILED {tag}"
        pin_checked += 1
    assert pin_checked >= comb(8, kod), f"work counter: pinned cores {tag}"
    # (3) identity, sampled over (Y, x)
    checks, incut = 0, 0
    cores_all = list(itertools.combinations(sorted(domn), kod))
    for _ in range(4000):
        Y = random.choice(cores_all)
        Yset = set(Y)
        avail = [x for x in domS if x * x % P not in Yset]
        x = random.choice(avail)
        Ssub = []
        for y in Y:
            for q in domS:
                if q * q % P == y: Ssub.append(q)
        Ssub.append(x)
        assert len(Ssub) == rp
        lhs = (top_dd(Ssub, [w[q] for q in Ssub]) == 0)
        rhs = (f_core(Y, wev, wod)(x) == w[x])
        assert lhs == rhs, f"IDENTITY FAILED {tag}"
        checks += 1; incut += lhs
    assert checks == 4000, f"work counter: sampled identity {tag}"
    # (2) M(t) over all cores
    assert len(cores_all) == comb(n, kod), f"work counter: cores {tag}"
    M = 0
    for Y in cores_all:
        f = f_core(Y, wev, wod)
        if sum(1 for x in domS if f(x) == w[x]) >= t: M += 1
    print(f"{tag}: planted |A0|={len(A0)} pairs={len(Y0)} pin_checks={pin_checked} "
          f"identity_sampled={checks} (in cut: {incut})  M({t})={M}  ALL OK")

def main():
    # ---------------- cell (16, 6) ----------------
    domS = mu(16)
    # random word
    w = {x: random.randrange(P) for x in domS}
    run_cell16(w, "S16 k6 random", tvals=[9, 10, 11])
    # planted word: f0 with 4 pairs + 2 singletons (t' = 10)
    f0 = tuple(random.randrange(P) for _ in range(6))
    slots = []
    seen = set()
    for x in domS:
        y = x * x % P
        if y not in seen:
            seen.add(y); slots.append((x, (P - x) % P))
    random.shuffle(slots)
    A = set()
    for x, xn in slots[:4]: A |= {x, xn}          # 4 full fibers
    A |= {slots[4][0], slots[5][0]}               # 2 singletons
    w2 = {}
    for x in domS:
        if x in A: w2[x] = peval(f0, x)
        else:
            v = random.randrange(P)
            while v == peval(f0, x): v = random.randrange(P)
            w2[x] = v
    run_cell16(w2, "S16 k6 planted(l=4,t'=10)", tvals=[9, 10])
    f0_16, slots16 = f0, list(slots)   # kept for the M controls

    # ---------------- cell (32, 14) ----------------
    domS = mu(32)
    f0 = tuple(random.randrange(P) for _ in range(14))
    slots = []
    seen = set()
    for x in domS:
        y = x * x % P
        if y not in seen:
            seen.add(y); slots.append((x, (P - x) % P))
    random.shuffle(slots)
    A = set()
    for x, xn in slots[:8]: A |= {x, xn}          # 8 full fibers
    for x, xn in slots[8:13]: A.add(x)            # 5 singletons  (t' = 21)
    w3 = {}
    for x in mu(32):
        if x in A: w3[x] = peval(f0, x)
        else:
            v = random.randrange(P)
            while v == peval(f0, x): v = random.randrange(P)
            w3[x] = v
    run_cell32(w3, f0, "S32 k14 planted(l=8,t'=21)", t=21)

    # M: mutation controls (16-cell planted objects)
    domS = mu(16)
    wev, wod = channel_words(w2, domS)
    Y = tuple(sorted(x * x % P for x, _ in slots16[:3]))  # 3 planted fibers
    f_good = f_core(Y, wev, wod)
    x_sing = slots16[4][0]                                # planted singleton
    assert f_good(x_sing) == w2[x_sing], "M setup: singleton agrees"
    wev_bad = dict(wev)
    wev_bad[Y[0]] = (wev_bad[Y[0]] + 1) % P
    f_bad = f_core(Y, wev_bad, wod)
    assert any(f_bad(x) != peval(f0_16, x) for x in domS), \
        "M: corrupted channel value not caught by PINNING"
    sub = [x for pair in slots16[:3] for x in pair] + [x_sing]
    assert len(sub) == 7 and len(pairs_and_fibers(set(sub))) == 3, "M setup"
    lhs = (top_dd(sub, [w2[q] for q in sub]) == 0)
    rhs_bad = (f_bad(x_sing) == w2[x_sing])
    assert lhs and not rhs_bad, \
        "M: stale core codeword not caught by IDENTITY"
    print("  M: mutation controls live (corrupted channel value breaks "
          "PINNING; stale core codeword breaks IDENTITY)")
    print("ALL EVEN-CELL CLAIMS VERIFIED")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
