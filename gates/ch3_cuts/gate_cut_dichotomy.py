#!/usr/bin/env python3
r"""Gate: the section form and the cube dichotomy (streamlined notes
v2, ch. 3: cut:form, cut:twisted, cut:dichotomy, cut:fire).

At (16,7), p = 65537 and 97:

  F1 (cut:form)      for random syndromes and random configurations
     (Y, H, xi), every section eta satisfies
     D_{S(eta)}(w) = sum_j beta_j(Y) e_j(eta_1 xi_1, ..., eta_h xi_h),
     with beta the folded syndrome vector (cut:folded) and the
     dictionary's sign convention detected and pinned once;
  F2 (cut:dichotomy) random twisted-symmetric forms with distinct-
     square twists: zero count <= 2^(h-1) or = 2^h exactly at phi = 0,
     nothing in between; the half bound is attained in the sample;
  F3 (cut:fire)      per configuration, the number of sections in the
     cut is <= 2^(h-1) unless the folded vector vanishes, in which
     case ALL 2^h sections lie in the cut -- checked for every
     configuration of every stratum at both primes.
  M  (mutation): a corrupted folded-syndrome coordinate breaks the F1
     section form; a joint (full) configuration misclassified as
     non-joint is rejected by F3's half bound. Hardened standard
     (F3 work counters: 1,107 configurations, 12,870 = C(16,8)
     sections per word).
"""

GATE = {
    "labels": ["cut:form", "cut:folded", "cut:twisted", "cut:dichotomy",
               "cut:fire", "cut:config"],
    "notes": "v2 ch.3 (twisted-symmetric forms; the dichotomy)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish.VsSpace"],
    "supersedes": ["landscape/verify_cube_dichotomy.py (stage 51, v2 layer)"],
    "regenerate": "python3 gates/ch3_cuts/gate_cut_dichotomy.py",
}

import random
import sys
from itertools import combinations, product
from math import comb

import vanish
import sys as _s, os as _o
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
from _lib import dd, esym as esym_vals

random.seed(29)
assert [int(v) for v in vanish.e_syms(97, [[3, 5, 7]])[0]] == [1, 15, 71, 8]


def detect_convention(p, s, k, vs, dom, idx):
    """Return the sign vector eps with D_S(w) = sum eps_j b_j e_j(Sbar)."""
    r = k + 1
    w = [random.randrange(p) for _ in range(s)]
    b = list(map(int, vs.syndrome(w)))
    S = random.sample(dom, r)
    Sbar = [x for x in dom if x not in S]
    e = esym_vals(p, Sbar)
    d = dd(p, S, [w[idx[x]] for x in S])
    plain = sum(b[j] * e[j] for j in range(s - r + 1)) % p
    alt = sum(b[j] * ((-1) ** j) * e[j] for j in range(s - r + 1)) % p
    assert d in (plain, alt)
    return 1 if d == plain else -1


def run_prime(p):
    s, k = 16, 7
    r, half = k + 1, s // 2
    dom = list(vanish.subgroup(p, s))
    dom8 = list(vanish.subgroup(p, half))
    idx = {x: i for i, x in enumerate(dom)}
    vs = vanish.VsSpace(p, s, k)
    sign = detect_convention(p, s, k, vs, dom, idx)

    root = {y: next(x for x in dom if x * x % p == y) for y in dom8}

    def beta(bp, Y, h):
        eY = esym_vals(p, Y)
        out = []
        for j in range(h + 1):
            acc = 0
            for m in range(len(eY)):
                if 2 * m + j <= s - r:
                    acc = (acc + (-1) ** m * bp[2 * m + j] * eY[m]) % p
            out.append(acc)
        return out

    # F1: the section form on random configurations
    art = {}
    w = [random.randrange(p) for _ in range(s)]
    b = list(map(int, vs.syndrome(w)))
    bp = [sign ** j * b[j] % p for j in range(len(b))]
    n_sec1 = 0
    for _ in range(20):
        ell = random.randrange(0, r // 2 + 1)
        h = r - 2 * ell
        Y = random.sample(dom8, ell)
        rest = [y for y in dom8 if y not in Y]
        Hs = random.sample(rest, h)
        # S-pairs: the remaining ell slots
        pair_slots = [y for y in rest if y not in Hs]
        assert len(pair_slots) == ell
        xis = [root[y] * random.choice((1, p - 1)) % p for y in Hs]
        bvec = beta(bp, Y, h)
        for eta in product((1, -1), repeat=h):
            S = []
            for y in pair_slots:
                S += [root[y], (p - root[y]) % p]
            for i, y in enumerate(Hs):
                S.append((-eta[i] * xis[i]) % p)     # S half = -eta*xi
            d = dd(p, S, [w[idx[x]] for x in S])
            pts = [eta[i] * xis[i] % p for i in range(h)]
            rhs = sum(bvec[j] * esym_vals(p, pts)[j]
                      for j in range(h + 1)) % p
            assert d == rhs, f"F1 p={p} ell={ell}"
            n_sec1 += 1
            art["f1"] = (d, list(bvec), list(pts))
    assert n_sec1 >= 20, "work counter: F1 sections"
    print(f"  p={p}: F1 section form exact (20 random configurations, "
          f"all sections)")

    # F2: the dichotomy on random twisted forms; attainment by the
    # explicit witness Q = e_h(eta x) + c with c = -prod x (zeros are
    # exactly the eta with prod eta = 1: 2^(h-1) of them)
    for h in (2, 3, 4):
        xs = random.sample(dom, h)
        while len({x * x % p for x in xs}) < h:
            xs = random.sample(dom, h)
        prodx = 1
        for x in xs:
            prodx = prodx * x % p
        phi = [0] * (h + 1)
        phi[0] = (-prodx) % p
        phi[h] = 1
        zeros = 0
        for eta in product((1, -1), repeat=h):
            pts = [eta[i] * xs[i] % p for i in range(h)]
            q = sum(phi[j] * esym_vals(p, pts)[j] for j in range(h + 1)) % p
            zeros += q == 0
        assert zeros == 2 ** (h - 1), f"F2 witness h={h}: {zeros}"
        n_nz = 0
        for _ in range(200):
            xs = random.sample(dom, h)
            while len({x * x % p for x in xs}) < h:
                xs = random.sample(dom, h)
            phi = [random.randrange(3) * random.randrange(p)
                   for _ in range(h + 1)]
            zeros = 0
            for eta in product((1, -1), repeat=h):
                pts = [eta[i] * xs[i] % p for i in range(h)]
                q = sum(phi[j] * esym_vals(p, pts)[j]
                        for j in range(h + 1)) % p
                zeros += q == 0
            if any(phi):
                assert zeros <= 2 ** (h - 1), f"F2 h={h}: {zeros}"
                n_nz += 1
            else:
                assert zeros == 2 ** h
        assert n_nz >= 150, f"work counter: F2 nonzero forms h={h}"
    print(f"  p={p}: F2 dichotomy (bound on 200 random forms/h; half "
          f"attained by the explicit witness)")

    # F3: fire on every configuration of every stratum
    for wtag, w in (("W", [random.randrange(p) for _ in range(s)]),
                    ("top", list(map(int, vanish.top_word(p, s, r, 12))))):
        b = list(map(int, vs.syndrome(w)))
        bp = [sign ** j * b[j] % p for j in range(len(b))]
        joint = full = n_cfg = n_sec3 = 0
        for ell in range(0, r // 2 + 1):
            h = r - 2 * ell
            for Y in combinations(dom8, ell):
                bvec = beta(bp, list(Y), h)
                is_joint = all(v == 0 for v in bvec)
                rest = [y for y in dom8 if y not in Y]
                for Hs in combinations(rest, h):
                    pair_slots = [y for y in rest if y not in Hs]
                    if len(pair_slots) != ell:
                        continue
                    xis = [root[y] for y in Hs]
                    incut = 0
                    for eta in product((1, -1), repeat=h):
                        S = []
                        for y in pair_slots:
                            S += [root[y], (p - root[y]) % p]
                        for i, y in enumerate(Hs):
                            S.append((-eta[i] * xis[i]) % p)
                        incut += dd(p, S, [w[idx[x]] for x in S]) == 0
                        n_sec3 += 1
                    n_cfg += 1
                    if is_joint:
                        assert incut == 2 ** h, f"F3 joint not full {wtag}"
                        full += 1
                        if "full" not in art or (art["full"][0] == 0
                                                 and h > 0):
                            art["full"] = (h, incut)
                    else:
                        assert incut <= 2 ** (h - 1), f"F3 over half {wtag}"
                joint += is_joint
        assert n_cfg == 1107, f"work counter: F3 configurations {n_cfg}"
        assert n_sec3 == comb(16, 8) == 12870, \
            f"work counter: F3 sections {n_sec3}"
        print(f"  p={p} {wtag}: F3 fire law on all configurations "
              f"(joint Y's: {joint}, full configs: {full})")
    return art


def main():
    run_prime(97)
    art = run_prime(65537)

    # M: mutation controls on the p = 65537 artifacts
    pp = 65537
    d, bvec, pts = art["f1"]
    bvec_bad = list(bvec)
    bvec_bad[0] = (bvec_bad[0] + 1) % pp
    rhs_bad = sum(bvec_bad[j] * esym_vals(pp, pts)[j]
                  for j in range(len(bvec_bad))) % pp
    assert d != rhs_bad, "M: corrupted folded syndrome passes the F1 form"
    assert "full" in art, "work counter: M full config"
    h, incut = art["full"]
    assert not (incut <= 2 ** (h - 1)), \
        "M: misclassified joint config passes F3's half bound"
    print("  M: mutation controls live (corrupted folded syndrome and "
          "misclassified joint config both rejected)")
    print("gate_cut_dichotomy: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
