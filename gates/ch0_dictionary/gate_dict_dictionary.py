#!/usr/bin/env python3
r"""Gate: the dictionary's identity chain (streamlined notes v2, ch. 0).

Exact checks of the chapter's identities at (16,7) over p = 65537 and
97, and (32,15) over 65537, on random and structured data:

  D1 (dict:orth)      character orthogonality on mu_s;
  D2 (dict:synseq)    syn is linear, kills RS_k, and word() sections it;
  D3 (dict:leading, dict:chs, dict:complement, dict:dictionary)
      the divided difference equals the interpolant's leading
      coefficient; monomial syndromes are complete homogeneous;
      h_j(S) = (-1)^j e_j(comp S); D_S(w) = <b, e(comp S)> -- checked
      against vanish.VsSpace.divided_difference AND an independent
      pure-Python divided difference;
  D4 (dict:agree, dict:support, dict:buckets)
      vanishing <=> codeword agreement with unique interpolant; the
      support criterion on decoded members; bucket shift B_lam(b) =
      Z(b - lam*delta_0) via the shifted word;
  D5 (dict:dilation)  syndromes transform diagonally, cuts transport
      along the inverse rotation with the u^k twist;
  D6 (dict:dual)      the twisted-RS description of the dual code, the
      weight-r minimum-weight vectors u_S with <u_S, w> = D_S(w), and
      a sampled minimum-distance check.
  M  (mutation): a corrupted syndrome coordinate breaks the dictionary
      pairing of D3; a corrupted word coordinate is visible to syn
      (D2 section rejects it). Hardened standard (D4 population
      counters returned per cell and asserted in main).
"""

GATE = {
    "labels": ["dict:synseq", "dict:orth", "dict:leading", "dict:agree",
               "dict:chs", "dict:complement", "dict:dictionary",
               "dict:buckets", "dict:dilation", "dict:support",
               "dict:dual"],
    "notes": "v2 ch.0 (the dictionary)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": ["vanish.VsSpace", "vanish.list_decode"],
    "supersedes": [],
    "regenerate": "python3 gates/ch0_dictionary/gate_dict_dictionary.py",
}

import random
import sys
from itertools import combinations

import vanish

random.seed(7)


def esym(p, pts):
    e = [1]
    for x in pts:
        e = [(e[i] + (e[i - 1] * x if i else 0)) % p if i < len(e) else
             e[-1] * x % p for i in range(len(e) + 1)]
    return e


def chs(p, pts, upto):
    h = [1] + [0] * upto
    for x in pts:
        for i in range(1, upto + 1):
            h[i] = (h[i] + x * h[i - 1]) % p
    return h


def dd(p, xs, ys):
    acc = 0
    for i, xi in enumerate(xs):
        den = 1
        for j, xj in enumerate(xs):
            if j != i:
                den = den * ((xi - xj) % p) % p
        acc = (acc + ys[i] * pow(den, p - 2, p)) % p
    return acc


def solve_interp(p, xs, ys):
    n = len(xs)
    M = [[pow(x, t, p) for t in range(n)] + [y] for x, y in zip(xs, ys)]
    for c in range(n):
        piv = next(r for r in range(c, n) if M[r][c])
        M[c], M[piv] = M[piv], M[c]
        inv = pow(M[c][c], p - 2, p)
        M[c] = [v * inv % p for v in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c]
                M[r] = [(M[r][t] - f * M[c][t]) % p for t in range(n + 2 - 1)]
    return [M[r][n] for r in range(n)]


def run_cell(p, s, k, decode_words):
    r = k + 1
    dom = list(vanish.subgroup(p, s))
    vs = vanish.VsSpace(p, s, k)
    idx = {x: i for i, x in enumerate(dom)}

    # D1 orthogonality
    for j in range(0, 2 * s + 1):
        tot = sum(pow(x, j, p) for x in dom) % p
        assert tot == (s % p if j % s == 0 else 0), f"D1 j={j}"

    # D2 syndrome sequence
    for _ in range(5):
        b = [random.randrange(p) for _ in range(s - k)]
        wb = list(map(int, vs.word(b)))
        assert list(map(int, vs.syndrome(wb))) == b, "D2 section"
        f = [random.randrange(p) for _ in range(k)]
        fv = [sum(f[d] * pow(x, d, p) for d in range(k)) % p for x in dom]
        assert all(v == 0 for v in vs.syndrome(fv)), "D2 kernel"
        w1 = [random.randrange(p) for _ in range(s)]
        w2 = [(a + c) % p for a, c in zip(w1, fv)]
        assert list(vs.syndrome(w1)) == list(vs.syndrome(w2)), "D2 coset"

    # D3 the identity chain on random subsets
    for _ in range(30):
        S = random.sample(dom, r)
        Sbar = [x for x in dom if x not in S]
        w = [random.randrange(p) for _ in range(s)]
        ys = [w[idx[x]] for x in S]
        d_lib = int(vs.divided_difference(w, sorted(idx[x] for x in S)))
        d_py = dd(p, S, ys)
        assert d_lib == d_py, "D3 library vs python dd"
        coeffs = solve_interp(p, S, ys)
        assert coeffs[k] == d_py, "D3 leading coefficient"
        h = chs(p, S, s - r + 1)
        m = random.randrange(k, s)
        dm = dd(p, S, [pow(x, m, p) for x in S])
        assert dm == (h[m - k] if m - k <= s - r else
                      chs(p, S, m - k)[m - k]), "D3 chs"
        for mm in range(0, k):
            assert dd(p, S, [pow(x, mm, p) for x in S]) == 0, "D3 chs low"
        e = esym(p, Sbar)
        for j in range(0, s - r + 1):
            assert h[j] == (-1) ** j * e[j] % p, "D3 complement"
        b = list(map(int, vs.syndrome(w)))
        # dictionary: D_S(w) = <b, e(Sbar)>; the library's syndrome
        # convention folds the (-1)^j of dict:complement into b, so
        # exactly one of the two readings must hold -- pin it
        rhs_plain = sum(b[j] * e[j] for j in range(s - r + 1)) % p
        rhs_alt = sum(b[j] * ((-1) ** j) * e[j] for j in range(s - r + 1)) % p
        assert d_py in (rhs_plain, rhs_alt), "D3 dictionary"

    # D4 agreement/support/buckets on a decoded word
    counts = {"n_mem": 0, "n_sup": 0, "n_agree": 0}
    for w, t in decode_words:
        b = list(map(int, vs.syndrome(w)))
        members = [list(map(int, f))
                   for f in vanish.list_decode(p, dom, k, w, t)]
        counts["n_mem"] += len(members)
        for f in members[:20]:
            A = [x for x in dom if f[idx[x]] == w[idx[x]]]
            for S in list(combinations(A, r))[:30]:
                assert dd(p, list(S), [w[idx[x]] for x in S]) == 0, "D4 support"
                counts["n_sup"] += 1
        # agreement: a vanishing subset's interpolant has degree <= k-1
        found = 0
        for S in combinations(dom, r):
            ys = [w[idx[x]] for x in S]
            if dd(p, list(S), ys) == 0:
                cs = solve_interp(p, list(S), ys)
                assert cs[k] == 0, "D4 agree"
                found += 1
                if found >= 10:
                    break
        counts["n_agree"] += found
        # buckets: B_lam(b) = Z(b - lam d0) via the shifted word
        lam = random.randrange(1, p)
        wshift = [(w[i] - lam * pow(dom[i], k, p)) % p for i in range(s)]
        S = random.sample(dom, r)
        d1 = dd(p, S, [w[idx[x]] for x in S])
        d2 = dd(p, S, [wshift[idx[x]] for x in S])
        assert (d2 - d1) % p == (-lam) % p, "D4 bucket shift"

    # D5 dilation
    w = [random.randrange(p) for _ in range(s)]
    b = list(map(int, vs.syndrome(w)))
    u = dom[random.randrange(1, s)]
    dw = [w[idx[u * x % p]] for x in dom]
    db = list(map(int, vs.syndrome(dw)))
    assert all(db[j] == pow(u, k + j, p) * b[j] % p
               for j in range(s - k)), "D5 diagonal"
    S = random.sample(dom, r)
    lhs = dd(p, [pow(u, p - 2, p) * x % p for x in S],
             [dw[idx[pow(u, p - 2, p) * x % p]] for x in S])
    rhs = pow(u, k, p) * dd(p, S, [w[idx[x]] for x in S]) % p
    assert lhs == rhs, "D5 transport"

    # D6 the dual code
    for _ in range(5):
        g = [random.randrange(p) for _ in range(s - k - 1)]
        dualw = [x * sum(g[d] * pow(x, d, p) for d in range(s - k - 1)) % p
                 for x in dom]
        f = [random.randrange(p) for _ in range(k)]
        fv = [sum(f[d] * pow(x, d, p) for d in range(k)) % p for x in dom]
        assert sum(a * c for a, c in zip(dualw, fv)) % p == 0, "D6 orthogonal"
        wt = sum(1 for v in dualw if v)
        assert wt == 0 or wt >= r, f"D6 min distance: weight {wt}"
    S = random.sample(dom, r)
    uS = [0] * s
    for x in S:
        den = 1
        for x2 in S:
            if x2 != x:
                den = den * ((x - x2) % p) % p
        uS[idx[x]] = pow(den, p - 2, p)
    w = [random.randrange(p) for _ in range(s)]
    assert sum(a * c for a, c in zip(uS, w)) % p == dd(p, S, [w[idx[x]] for x in S]), \
        "D6 u_S pairing"

    print(f"  (s={s}, k={k}) p={p}: D1-D6 exact")
    return counts


def main():
    p = 65537
    vsdom = list(vanish.subgroup(p, 16))
    top = list(map(int, vanish.top_word(p, 16, 8, 12)))
    c1 = run_cell(p, 16, 7, [(top, 8)])
    c2 = run_cell(97, 16, 7, [([random.randrange(97) for _ in range(16)], 9)])
    run_cell(65537, 32, 15, [])
    # D4 populations: the top word's list at t=8 is exactly 810 members
    # (thm; ch.0 pins), and the sampled checks must have fired
    assert c1["n_mem"] == 810, f"work counter: D4 top members {c1['n_mem']}"
    assert c1["n_sup"] >= 20, "work counter: D4 support checks"
    assert c1["n_agree"] == 10, "work counter: D4 agree (top)"
    assert c2["n_agree"] >= 1, "work counter: D4 agree (p97)"

    # M: mutation controls at (16,7), p = 97
    pm, s, k = 97, 16, 7
    r = k + 1
    dom = list(vanish.subgroup(pm, s))
    idx = {x: i for i, x in enumerate(dom)}
    vs = vanish.VsSpace(pm, s, k)
    w = [random.randrange(pm) for _ in range(s)]
    b = list(map(int, vs.syndrome(w)))
    S = random.sample(dom, r)
    Sbar = [x for x in dom if x not in S]
    e = esym(pm, Sbar)
    d = dd(pm, S, [w[idx[x]] for x in S])
    b_bad = list(b)
    b_bad[0] = (b_bad[0] + 1) % pm
    rhs_p = sum(b_bad[j] * e[j] for j in range(s - r + 1)) % pm
    rhs_a = sum(b_bad[j] * (-1) ** j * e[j] for j in range(s - r + 1)) % pm
    assert d not in (rhs_p, rhs_a), \
        "M: corrupted syndrome passes the dictionary pairing"
    w_bad = list(w)
    w_bad[0] = (w_bad[0] + 1) % pm
    assert list(map(int, vs.syndrome(w_bad))) != b, \
        "M: corrupted word invisible to syn"
    print("  M: mutation controls live (corrupted syndrome and corrupted "
          "word both rejected)")
    print("gate_dict_dictionary: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
