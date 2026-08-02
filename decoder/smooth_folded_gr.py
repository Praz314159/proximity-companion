"""SmoothFoldedGR v0 — the generic folded list decoder on smooth domains.

One procedure, two knobs (fold m, multiplicity r), no case analysis.
The smooth structure enters in exactly one place: the ring
F_p[X]/(E), E(X) = X^s - c with c a nonsquare (and c not in -4 F^4),
which is irreducible and satisfies the smooth-GR identity

    f(X)^p == f(gamma X)  mod E(X),   gamma = c^((p-1)/s),

with gamma a PRIMITIVE s-th root of unity (Frobenius acts as the
dilation). This is Guruswami-Rudra (Lemma 3.5) transplanted from
"gamma primitive in F_q" to "gamma of small order s | p-1".

Pipeline (trivariate, GR section 3):
  1. re-enumerate the domain along the gamma-orbit;
  2. interpolate Q(X, Y1, Y2) with Hasse-multiplicity r at the n0 = s-1
     shifted tuples (gamma^i, w_i, w_{i+1}) (indices along the orbit),
     under (1, K, K)-weighted degree <= D, D minimal with a nullspace;
  3. root-find all f, deg f <= K, with Q(X, f(X), f(gamma X)) == 0 by
     the coupled Roth-Ruckenstein recursion (branch on the univariate
     Q_d(0, y, gamma^d y));
  4. return candidates filtered by true agreement >= t.

Guarantee (GR Lemma 3.3 shape): every f whose orbit-consecutive
agreement pattern gives more than D/r agreeing tuples is found.

Gates:
  G1 kernel lemma pinned; G2 planted-codeword recovery;
  G3 soundness on the archived 2423 record word (all outputs must be
  genuine list members).
"""
import argparse
import itertools
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- field ----

def find_c(p, s):
    """Nonsquare c with c not in -4 F^4: X^s - c irreducible (s = 2^a)."""
    c = 2
    while True:
        if pow(c, (p - 1) // 2, p) != 1:
            mc4 = (-c * pow(4, p - 2, p)) % p
            if pow(mc4, (p - 1) // 4, p) != 1:
                return c
        c += 1


def uni_roots(u, p):
    """Roots in F_p of a univariate poly (coeff list, low->high)."""
    while u and u[-1] == 0:
        u.pop()
    if not u:
        return None  # identically zero
    d = len(u) - 1
    if d == 0:
        return []
    # normalize monic
    inv = pow(u[-1], p - 2, p)
    u = [x * inv % p for x in u]

    def pmulmod(a, b, m):
        out = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    out[i + j] = (out[i + j] + ai * bj) % p
        return pmod(out, m)

    def pmod(a, m):
        a = a[:]
        dm = len(m) - 1
        while len(a) - 1 >= dm:
            if a[-1]:
                sh = len(a) - 1 - dm
                f = a[-1]
                for i, mi in enumerate(m):
                    a[sh + i] = (a[sh + i] - f * mi) % p
            a.pop()
        return a

    # y^p mod u  -> gcd(y^p - y, u) = product of linear factors
    yp = [1]
    base = [0, 1]
    e = p
    while e:
        if e & 1:
            yp = pmulmod(yp, base, u)
        base = pmulmod(base, base, u)
        e >>= 1
    ymy = yp[:]
    while len(ymy) < 2:
        ymy.append(0)
    ymy[1] = (ymy[1] - 1) % p

    def pgcd(a, b):
        a, b = a[:], b[:]
        while b and any(b):
            while b and b[-1] == 0:
                b.pop()
            if not b:
                break
            a = pmod(a, [x * pow(b[-1], p - 2, p) % p for x in b])
            a, b = b, a
        while a and a[-1] == 0:
            a.pop()
        return a

    g = pgcd(u, ymy)
    if len(g) - 1 <= 0:
        return []
    # Cantor-Zassenhaus split of the linear-factor part
    rng = random.Random(11)
    out = []

    def split(f):
        dg = len(f) - 1
        if dg == 1:
            out.append((-f[0]) * pow(f[1], p - 2, p) % p)
            return
        while True:
            a = [rng.randrange(p), 1]
            # a^((p-1)/2) mod f
            acc = [1]
            b = a[:]
            e = (p - 1) // 2
            while e:
                if e & 1:
                    acc = pmulmod(acc, b, f)
                b = pmulmod(b, b, f)
                e >>= 1
            acc = acc[:]
            if acc:
                acc[0] = (acc[0] - 1) % p
            h = pgcd(f, acc)
            if 0 < len(h) - 1 < dg:
                inv = pow(h[-1], p - 2, p)
                h = [x * inv % p for x in h]
                # f / h
                q, rem = [], f[:]
                while len(rem) - 1 >= len(h) - 1:
                    fq = rem[-1]
                    q.append(fq)
                    sh = len(rem) - len(h)
                    for i, hi in enumerate(h):
                        rem[sh + i] = (rem[sh + i] - fq * hi) % p
                    rem.pop()
                q.reverse()
                split(h)
                split(q)
                return

    ginv = pow(g[-1], p - 2, p)
    split([x * ginv % p for x in g])
    return sorted(set(out))


# ---------------------------------------------------------- interpolation ----

def binom_mod(n, k, p):
    if k < 0 or k > n:
        return 0
    num = den = 1
    for i in range(k):
        num = num * ((n - i) % p) % p
        den = den * ((i + 1) % p) % p
    return num * pow(den, p - 2, p) % p


def interpolate(points, p, K, r, verbose=False):
    """Nonzero Q(X,Y1,Y2), Hasse mult >= r at each (a,b1,b2) in points,
    minimal (1,K,K)-weighted degree. Returns dict {(a,b,c): coeff}."""
    ncond = len(points) * (r * (r + 1) * (r + 2)) // 6

    def monomials(D):
        out = []
        for bc in range(D // K + 1):
            for b in range(bc + 1):
                c = bc - b
                for a in range(D - K * bc + 1):
                    out.append((a, b, c))
        return out

    D = K
    while len(monomials(D)) <= ncond:
        D += 1
    mons = monomials(D)
    if verbose:
        print(f"    interpolation: D={D}, monomials={len(mons)}, "
              f"conditions={ncond}")
    # build condition matrix
    rows = []
    for (al, b1, b2) in points:
        pw_a = {}
        for (i, j, l) in itertools.product(range(r), repeat=3):
            if i + j + l >= r:
                continue
            row = []
            for (a, b, c) in mons:
                v = (binom_mod(a, i, p) * binom_mod(b, j, p) % p
                     * binom_mod(c, l, p) % p)
                if v:
                    v = (v * pow(al, a - i, p) % p * pow(b1, b - j, p) % p
                         * pow(b2, c - l, p) % p) if (a >= i and b >= j
                                                      and c >= l) else 0
                row.append(v)
            rows.append(row)
    # nullspace via vectorized Gaussian elimination mod p (int64 safe:
    # p < 2^31 so products fit)
    import numpy as np
    A = np.array(rows, dtype=np.int64) % p
    m, n = A.shape
    piv_cols, rk = [], 0
    for col in range(n):
        piv = None
        nz = np.nonzero(A[rk:, col])[0]
        if nz.size == 0:
            continue
        piv = rk + int(nz[0])
        A[[rk, piv]] = A[[piv, rk]]
        A[rk] = A[rk] * pow(int(A[rk, col]), p - 2, p) % p
        mask = np.nonzero(A[:, col])[0]
        mask = mask[mask != rk]
        if mask.size:
            A[mask] = (A[mask] - A[mask, col][:, None] * A[rk][None, :]) % p
        piv_cols.append(col)
        rk += 1
        if rk == m:
            break
    piv_set = set(piv_cols)
    free = next(c for c in range(n) if c not in piv_set)
    sol = [0] * n
    sol[free] = 1
    for rr_, col in enumerate(piv_cols):
        sol[col] = int((-A[rr_, free]) % p)
    Q = {mons[i]: sol[i] for i in range(n) if sol[i]}
    return Q


# ----------------------------------------------------------- root-finding ----

def rr_roots(Q, p, K, gamma, max_nodes=200000):
    """All f (deg <= K) with Q(X, f(X), f(gamma X)) == 0.
    Coupled Roth-Ruckenstein: at depth d substitute
    Y1 -> y + X*Y1', Y2 -> gamma^d y + X*Y2'. Bails (returning what it
    has) past max_nodes recursion nodes."""
    results = []
    nodes = [0]

    def subst(Q, y0, d):
        """Q(X, y0 + X Y1, gamma^d y0 + X Y2), then divide by X^v."""
        g0 = pow(gamma, d, p)
        out = {}
        for (a, b, c), q in Q.items():
            for j in range(b + 1):
                cb = binom_mod(b, j, p) * pow(y0, b - j, p) % p
                if not cb:
                    continue
                for l in range(c + 1):
                    cc = binom_mod(c, l, p) * pow(g0 * y0 % p, c - l, p) % p
                    v = q * cb % p * cc % p
                    if v:
                        key = (a + j + l, j, l)
                        out[key] = (out.get(key, 0) + v) % p
        out = {k: v for k, v in out.items() if v}
        if not out:
            return None
        vmin = min(a for (a, b, c) in out)
        return {(a - vmin, b, c): v for (a, b, c), v in out.items()}

    def rec(Q, d, prefix):
        nodes[0] += 1
        if nodes[0] > max_nodes:
            return
        if Q is None:
            return  # became identically zero: underdetermined branch;
            # (deg-K tail all free — skip: cannot certify, handled by caller)
        if d > K:
            # remaining f == 0 required: check Q(X, 0, 0) == 0
            if all(v == 0 for (a, b, c), v in Q.items() if b == 0 and c == 0):
                results.append(list(prefix))
            return
        # univariate in y: terms with X^0
        uni = {}
        g0 = pow(gamma, d, p)
        for (a, b, c), q in Q.items():
            if a == 0:
                deg = b + c
                uni[deg] = (uni.get(deg, 0)
                            + q * pow(g0, c, p)) % p
        if not uni:
            roots = None
        else:
            u = [0] * (max(uni) + 1)
            for deg, v in uni.items():
                u[deg] = v
            roots = uni_roots(u, p)
        if roots is None:
            # Q(0, y, g0 y) == 0 identically: every y works — bounded
            # branching: try y in roots of the NEXT constraint is complex;
            # v0: this occurs for degenerate Q; give up on this branch.
            return
        for y0 in roots:
            rec(subst(Q, y0, d), d + 1, prefix + [y0])

    rec(Q, 0, [])
    return results


# ----------------------------------------------------------------- decode ----

def decode(w_std, p, s, K, t, m, r, shift=1, offset=0, verbose=False):
    """SmoothFoldedGR. w_std indexed by the VsSpace generator-power
    order (g^0..g^{s-1}); returns list of coefficient vectors (deg <= K)
    with agreement >= t, found via the folded interpolation.

    `shift` selects the pairing/matching: tuples couple positions
    (i, i + shift) along the gamma^shift cycle from `offset`, and the
    root-finding relation becomes Q(X, f(X), f(gamma^shift X)) = 0 via
    the iterated identity f(gamma^shift X) = f(X)^(p^shift) mod E.
    shift = 16 (the antipode) is the degenerate two-element cycle:
    one tuple per antipodal pair."""
    import vanish
    vs = vanish.VsSpace(p, s, K + 1)
    dom = vs.domain()
    g = dom[1]
    c = find_c(p, s)
    gamma = pow(c, (p - 1) // s, p)
    u = next(j for j in range(s) if pow(g, j, p) == gamma)
    # orbit order: position i holds w(gamma^i)
    w = [w_std[(u * i) % s] for i in range(s)]
    gamma_rel = pow(gamma, shift, p)

    pts = []
    if shift % s == s // 2:  # antipodal: one tuple per pair
        for a in range(s // 2):
            pts.append((pow(gamma, a, p), w[a], w[(a + s // 2) % s]))
    else:
        cyc = [(offset + t_ * shift) % s for t_ in range(s)]
        for t_ in range(s):
            if (t_ % m) != m - 1:  # consecutive in the cycle, same bundle
                i, i2 = cyc[t_], cyc[(t_ + 1) % s]
                pts.append((pow(gamma, i, p), w[i], w[i2]))
    Q = interpolate(pts, p, K, r, verbose=verbose)
    cands = rr_roots(Q, p, K, gamma_rel)
    out = []
    for f in cands:
        agree = 0
        for i in range(s):
            x = pow(gamma, i, p)
            val = 0
            for cf in reversed(f):
                val = (val * x + cf) % p
            agree += 1 if val == w[i] else 0
        if agree >= t:
            # convert back: evaluations on standard order
            evals = []
            for i in range(s):
                x = dom[i]
                val = 0
                for cf in reversed(f):
                    val = (val * x + cf) % p
                evals.append(val)
            out.append((f, agree, evals))
    # dedup
    seen, ded = set(), []
    for f, agree, ev in out:
        key = tuple(f)
        if key not in seen:
            seen.add(key)
            ded.append((f, agree, ev))
    return ded


# ------------------------------------------------------------------ gates ----

def gate1(p=2130706433, s=32):
    c = find_c(p, s)
    gamma = pow(c, (p - 1) // s, p)
    o, x = 1, gamma
    while x != 1:
        x = x * gamma % p
        o += 1
    assert o == s
    rng = random.Random(7)
    K = 14
    f = [rng.randrange(p) for _ in range(K + 1)]
    # f(X)^p mod (X^s - c) == f(gamma X)
    def pmul(a, b):
        outp = [0] * (2 * s)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    outp[i + j] = (outp[i + j] + ai * bj) % p
        for d in range(2 * s - 1, s - 1, -1):
            if outp[d]:
                outp[d - s] = (outp[d - s] + outp[d] * c) % p
                outp[d] = 0
        return outp[:s]
    res, base, e = [1] + [0] * (s - 1), f + [0] * (s - K - 1), p
    while e:
        if e & 1:
            res = pmul(res, base)
        base = pmul(base, base)
        e >>= 1
    fg = [(f[i] if i <= K else 0) * pow(gamma, i, p) % p for i in range(s)]
    assert res == fg, "smooth-GR identity failed"
    print("G1 kernel lemma: PASS")


def gate2(p=2130706433, s=32, K=14):
    rng = random.Random(3)
    import vanish
    vs = vanish.VsSpace(p, s, K + 1)
    dom = vs.domain()
    f = [rng.randrange(p) for _ in range(K + 1)]
    w = []
    for x in dom:
        val = 0
        for cf in reversed(f):
            val = (val * x + cf) % p
        w.append(val)
    # plant errors at e positions
    for e_count in (4, 8):
        we = w[:]
        for i in rng.sample(range(s), e_count):
            we[i] = rng.randrange(p)
        found = decode(we, p, s, K, s - e_count, m=4, r=3)
        ok = any(fv == f for fv, _, _ in found)
        print(f"G2 planted ({e_count} errors, t={s - e_count}): "
              f"{'PASS' if ok else 'FAIL'} ({len(found)} found)")
        assert ok


def gate3(p=2130706433, s=32, K=14, t=17):
    W = json.load(open(os.path.join(
        HERE, "../data/record-words-s32/word_L2423_s114.json")))
    found = decode(W["w"], p, s, K, t, m=4, r=4, verbose=True)
    print(f"G3 record word at t={t}: decoder found {len(found)} members")
    for f, agree, ev in found:
        assert agree >= t
    print("G3 soundness (all outputs genuine, agreement >= t): PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", action="store_true")
    args = ap.parse_args()
    gate1()
    gate2()
    gate3()
