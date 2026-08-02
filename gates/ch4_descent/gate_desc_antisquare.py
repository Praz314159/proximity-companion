#!/usr/bin/env python3
"""s19 — FT-2, the correlated-list bound (2026-07-30).

Gates the two-regime proof of FT-2 (notes/07_topcut.tex, lem:tc-ft2,
lem:tc-pin, lem:tc-deep, thm:tc-ft2, rem:tc-ft2band).

Setup. Folded blocklength n = s/2, even code deg < k_e = ceil(k/2), odd
code deg < k_o = floor(k/2), so k_e + k_o = k.  The joint folded list is
    J_F(w_e,w_o) = {(g,h) : |A_g cap B_h| >= F},
A_g the agreement set of g with w_e, B_h that of h with w_o.  Depth of a
folded codeword is its surplus agreement m(g) = |A_g| - F.

Claims gated here.
  A (lem:tc-pin)  m(g) <= F - k_o                 ==> at most one h per g.
  B (lem:tc-deep) m(g_0) > n - 2F + k_e - 1       ==> Lam_F(w_e) = {g_0}.
  C (thm:tc-ft2)  3F >= n + k - 1                 ==> |J_F| <= max(|Lam_e|,|Lam_o|).
  D (rem:tc-ft2band) outside coverage the band
        F - k_o < m <= n - 2F + k_e - 1
    is real, not vacuous: the per-g inner factor is observed to exceed 1
    at band depths.  Note it also exceeds 1 at depths PAST the band, but
    harmlessly, since claim B makes those lists singletons and thm:tc-ft2
    charges them to |Lam_o|.  Below the band it is always 1, which is
    claim A.

Lists are enumerated exhaustively by interpolating through every
k-subset, so nothing here is sampled at the codeword level; only the
words are sampled.

V2 PORT (2026-08-02): claims A/B/C are desc:pin / desc:alone /
desc:antisquare of the streamlined notes v2 ch. 4 (the v1 labels
lem:tc-pin / lem:tc-deep / thm:tc-ft2 cited below are their source
forms); claim D exhibits the band the v2 master's middle range
charges through cores.

M (mutation): on one cheap codeword record, a corrupted word drops a
full-agreement codeword below the F-filter, and a corrupted codeword
coefficient empties its agreement set. Hardened standard.

LIBRARY NOTE (2026-08-02 duplication pass): this gate's ported body
hand-rolls interpolation/evaluation helpers inherited from its
suite-era source; the re-base onto the rs/pencil module (vanish
issue #30) replaces them wholesale, with the current body retained
as the parity mirror at that port.
"""

GATE = {
    "labels": ["desc:pin", "desc:alone", "desc:antisquare"],
    "notes": "v2 ch.4 sec 4.4 (anti-squaring; claims A/B/C; D = the band's reality, consumed by desc:master's middle range)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": [],
    "supersedes": ["suite/s19_ft2_correlated.py"],
    "regenerate": "python3 gates/ch4_descent/gate_desc_antisquare.py",
}
import itertools
import os
import random
import sys

def report(name, checks):
    ok = all(p for _, p, _ in checks)
    for l, p, d in checks:
        print(f"  [{'PASS' if p else 'FAIL'}] {l}: {d}")
    print(f"{name}: {'ALL PASS' if ok else 'FAILURES PRESENT'}")
    return ok


def prime_factors(n):
    f, d = [], 2
    while d * d <= n:
        while n % d == 0:
            f.append(d)
            n //= d
        d += 1
    if n > 1:
        f.append(n)
    return f


def roots_of_unity(p, n):
    for g in range(2, p):
        if pow(g, n, p) == 1 and all(pow(g, n // q, p) != 1
                                     for q in set(prime_factors(n))):
            return [pow(g, i, p) for i in range(n)]
    raise ValueError(f"no element of order {n} mod {p}")


def interpolate(pts, vals, p):
    m = len(pts)
    coeffs = [0] * m
    for i in range(m):
        num, deg, den = [1] + [0] * m, 0, 1
        for j in range(m):
            if j == i:
                continue
            new = [0] * (m + 1)
            for d in range(deg + 1):
                new[d + 1] = (new[d + 1] + num[d]) % p
                new[d] = (new[d] - num[d] * pts[j]) % p
            num, deg = new, deg + 1
            den = den * (pts[i] - pts[j]) % p
        scale = pow(den, p - 2, p) * vals[i] % p
        for d in range(m):
            coeffs[d] = (coeffs[d] + num[d] * scale) % p
    return tuple(coeffs)


def evalp(c, x, p):
    r = 0
    for a in reversed(c):
        r = (r * x + a) % p
    return r


def codewords(dom, w, kk, p):
    """Every codeword of degree < kk with agreement >= kk, and its
    agreement set. Exhaustive: any such codeword is pinned by some
    kk-subset of its own agreement set."""
    n = len(dom)
    out = {}
    for S in itertools.combinations(range(n), kk):
        c = interpolate([dom[i] for i in S], [w[i] for i in S], p)
        if c in out:
            continue
        out[c] = frozenset(i for i in range(n) if evalp(c, dom[i], p) == w[i])
    return out


def sample_words(dom, n, k_e, k_o, p, style, rng):
    """Word pairs spanning the regimes: generic, near-code (shallow to
    deep), and glued-codeword (large even list)."""
    if style == 0:
        return ([rng.randrange(p) for _ in range(n)],
                [rng.randrange(p) for _ in range(n)])
    if style == 1:
        c = tuple(rng.randrange(p) for _ in range(k_e))
        we = [evalp(c, x, p) for x in dom]
        for _ in range(rng.randrange(0, n // 2 + 1)):
            we[rng.randrange(n)] = rng.randrange(p)
        return we, [rng.randrange(p) for _ in range(n)]
    if style == 2:
        c = tuple(rng.randrange(p) for _ in range(k_e))
        d = tuple(rng.randrange(p) for _ in range(k_o))
        we = [evalp(c, x, p) for x in dom]
        wo = [evalp(d, x, p) for x in dom]
        for _ in range(rng.randrange(0, n // 2 + 1)):
            we[rng.randrange(n)] = rng.randrange(p)
            wo[rng.randrange(n)] = rng.randrange(p)
        return we, wo
    c1 = tuple(rng.randrange(p) for _ in range(k_e))
    c2 = tuple(rng.randrange(p) for _ in range(k_e))
    we = [evalp(c1 if i < n // 2 else c2, dom[i], p) for i in range(n)]
    d = tuple(rng.randrange(p) for _ in range(k_o))
    wo = [evalp(d, x, p) for x in dom]
    for _ in range(rng.randrange(0, 3)):
        wo[rng.randrange(n)] = rng.randrange(p)
    return we, wo


def scan(s, k, p, F, trials, seed):
    n, k_e, k_o = s // 2, (k + 1) // 2, k // 2
    dom = roots_of_unity(p, n)
    rng = random.Random(seed)
    covered = 3 * F >= n + k - 1
    lo, hi = F - k_o, n - 2 * F + k_e - 1
    res = {"A": [0, 0], "B": [0, 0], "C": [0, 0],
           "band_factor_gt1": 0, "band_seen": 0,
           "outband_factor_gt1": 0, "nonempty": 0, "maxratio": 0.0,
           "covered": covered, "band": (lo, hi), "k_e": k_e, "k_o": k_o,
           "n": n, "trials_done": 0}
    for t in range(trials):
        res["trials_done"] += 1
        we, wo = sample_words(dom, n, k_e, k_o, p, t % 4, rng)
        Ge, Ho = codewords(dom, we, k_e, p), codewords(dom, wo, k_o, p)
        LE = [(c, A) for c, A in Ge.items() if len(A) >= F]
        LO = [(c, B) for c, B in Ho.items() if len(B) >= F]
        if not LE or not LO:
            continue
        res["nonempty"] += 1
        JF, per = 0, []
        for _, A in LE:
            cnt = sum(1 for _, B in LO if len(A & B) >= F)
            JF += cnt
            per.append((len(A) - F, cnt))
        depths = [m for m, _ in per]

        if max(depths) <= F - k_o:                      # claim A
            res["A"][1] += 1
            res["A"][0] += all(c <= 1 for _, c in per)
        if max(depths) > n - 2 * F + k_e - 1:           # claim B
            res["B"][1] += 1
            res["B"][0] += (len(LE) == 1)
        mx = max(len(LE), len(LO))
        res["maxratio"] = max(res["maxratio"], JF / mx)
        if covered:                                     # claim C
            res["C"][1] += 1
            res["C"][0] += (JF <= mx)
        for m, c in per:                                # claim D
            if lo < m <= hi:
                res["band_seen"] += 1
                res["band_factor_gt1"] += (c > 1)
            elif m <= F - k_o and c > 1:
                res["outband_factor_gt1"] += 1          # would refute claim A
    return res


CELLS = [(16, 7, 97, 5), (16, 7, 97, 6), (16, 9, 97, 6), (16, 9, 97, 7),
         (16, 11, 97, 7), (16, 11, 97, 8), (16, 13, 97, 8),
         (32, 15, 97, 9), (32, 15, 97, 10), (32, 15, 97, 11),
         (32, 13, 97, 8), (32, 11, 97, 8), (32, 21, 97, 12)]

# Uncovered cells whose band the sampler is known to populate.  Every
# non-degenerate cell at n = 8 satisfies the coverage condition, so the
# band can only be exhibited at n = 16 and up.
BAND_CELLS = [(32, 15, 97, 9, 5), (32, 13, 97, 8, 5)]


def main():
    checks, band_hits, outband_hits = [], 0, 0
    n_cells = 0
    app = {"A": 0, "B": 0, "C": 0, "nonempty": 0}
    for (s, k, p, F) in CELLS:
        k_e = (k + 1) // 2
        if F <= k_e:                     # F <= k_e makes every subset a list member
            continue
        trials = 200 if s == 16 else 40
        r = scan(s, k, p, F, trials, 42)
        assert r["trials_done"] == trials, "work counter: trials"
        n_cells += 1
        app["A"] += r["A"][1]
        app["B"] += r["B"][1]
        app["C"] += r["C"][1]
        app["nonempty"] += r["nonempty"]
        tag = f"({s},{k},F={F})"
        checks.append((f"{tag} A: shallow g pins h",
                       r["A"][0] == r["A"][1],
                       f"{r['A'][0]}/{r['A'][1]}"))
        checks.append((f"{tag} B: deep g is alone",
                       r["B"][0] == r["B"][1],
                       f"{r['B'][0]}/{r['B'][1]}"))
        if r["covered"]:
            checks.append((f"{tag} C: |J_F| <= max(|Lam_e|,|Lam_o|)",
                           r["C"][0] == r["C"][1],
                           f"{r['C'][0]}/{r['C'][1]}, max ratio "
                           f"{r['maxratio']:.2f}"))
        band_hits += r["band_factor_gt1"]
        outband_hits += r["outband_factor_gt1"]

    # work counters: no cell was skipped, no trial loop truncated, and
    # every claim's applicable population is at least its (seeded,
    # deterministic) s = 16 floor -- vacuous 0/0 cell checks cannot hide.
    assert n_cells == 13, "work counter: cells"
    assert app["A"] >= 182, f"work counter: claim-A instances {app['A']}"
    assert app["B"] >= 121, f"work counter: claim-B instances {app['B']}"
    assert app["C"] >= 191, f"work counter: claim-C instances {app['C']}"
    assert app["nonempty"] >= 191, \
        f"work counter: nonempty instances {app['nonempty']}"

    for (s, k, p, F, seed) in BAND_CELLS:
        r = scan(s, k, p, F, 60, seed)
        assert r["trials_done"] == 60, "work counter: band trials"
        band_hits += r["band_factor_gt1"]
        outband_hits += r["outband_factor_gt1"]
        checks.append((f"({s},{k},F={F}) band m in {r['band']} is populated",
                       r["band_seen"] > 0, f"{r['band_seen']} g's at band depth"))

    checks.append(("D: inner factor is never > 1 below the band "
                   "(global form of claim A)",
                   outband_hits == 0, f"{outband_hits} counterexamples"))
    checks.append(("D: the band is populated (residue is real, not vacuous)",
                   band_hits > 0,
                   f"{band_hits} band depths where pinning fails"))

    # M: mutation controls (one cheap codeword record at n = 8)
    p, F_m = 97, 8
    domm = roots_of_unity(p, 8)
    rngm = random.Random(7)
    c0 = tuple(rngm.randrange(p) for _ in range(4))       # k_e = 4
    wem = [evalp(c0, x, p) for x in domm]
    A0 = frozenset(i for i in range(8) if evalp(c0, domm[i], p) == wem[i])
    assert len(A0) == 8 >= F_m, "M setup: full agreement"
    wem_bad = list(wem)
    wem_bad[0] = (wem_bad[0] + 1) % p
    G = codewords(domm, wem_bad, 4, p)
    assert c0 in G and not (len(G[c0]) >= F_m), \
        "M: corrupted word not rejected by the F-agreement filter"
    c_bad = ((c0[0] + 1) % p,) + c0[1:]
    A_bad = frozenset(i for i in range(8)
                      if evalp(c_bad, domm[i], p) == wem[i])
    assert not (len(A_bad) >= F_m), \
        "M: corrupted codeword coefficient not rejected by the F-filter"
    print("  M: mutation controls live (corrupted word and corrupted "
          "codeword coefficient both fall below the F-agreement filter)")

    ok = report("s19_ft2_correlated", checks)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
