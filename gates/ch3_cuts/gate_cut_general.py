#!/usr/bin/env python3
r"""Gate: the general cut bound (streamlined notes v2, ch. 3:
cut:general, cut:strata), with an off-rung probe.

At the rung cell (16,7) -- where r = s/2, the standing regime of the
chapter -- for the top word, the W18/W14 extremals, and random words
at both primes:

  G1 (cut:strata)   the stratum decomposition sums to the cut, and
     matches vanish.VsSpace.strata_counts;
  G2 (cut:general)  |Z^(l)(b)| <= 2^(h-1) (N^(l) + J_l(b) *
     C(s/2-l, l)) with J_l computed directly from the folded
     functionals -- the bound as displayed in the notes.

  G3 (off-rung probe, r != s/2): at (16,5) the chapter's rung-implicit
     bookkeeping is tested: the complement of a stratum-l member has
     l' = s/2 + l - r full slots (NOT l), the folded functionals live
     on Y' of size l', and the bound holds in the corrected form
         |Z^(l)| <= 2^(h-1) (C(s/2,l') C(s/2-l',h) + J'_{l'} C(s/2-l',h)).
     The gate asserts the corrected form and REPORTS whether the
     notes' displayed form (with l in place of l' and C(s/2-l, l))
     also holds -- a finding for the ch. 3 prose, not a failure of
     the mathematics at the rung. The p = 65537 leg PLANTS its cut
     (a random cut is empty w.h.p. at large p): two disjoint members
     built from degree <= k-1 polynomials, one per stratum l = 0, 1,
     so the corrected bound is exercised populated at both primes.

  M (mutation): a corrupted word coordinate is caught by the G1
     strata cross-check; a corrupted syndrome coordinate fails the
     dictionary-convention pin. Hardened standard (exhaustive subset
     counters per cell; off-rung population counter).
"""

GATE = {
    "labels": ["cut:general", "cut:strata"],
    "notes": "v2 ch.3 (the general cut bound)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish.VsSpace"],
    "supersedes": ["landscape/verify_general_cut.py (stage 48, v2 layer)"],
    "regenerate": "python3 gates/ch3_cuts/gate_cut_general.py",
}

import random
import sys
from itertools import combinations
from math import comb

import vanish
import sys as _s, os as _o
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
from _lib import dd, esym as esym_vals

random.seed(31)
assert [int(v) for v in vanish.e_syms(97, [[3, 5, 7]])[0]] == [1, 15, 71, 8]

W18 = [14274, 45571, 60798, 30803, 16774, 53622, 23957, 63873,
       57198, 44950, 44028, 28126, 25267, 3166, 17634, 55356]


def analyze(p, s, k, w, tag, rung_pins=False, out=None):
    r = k + 1
    half = s // 2
    dom = list(vanish.subgroup(p, s))
    dom_h = list(vanish.subgroup(p, half))
    idx = {x: i for i, x in enumerate(dom)}
    anti = {x: (p - x) % p for x in dom}

    # strata by direct enumeration
    strata = {}
    cutset = set()
    n_sub = 0
    for S in combinations(range(s), r):
        n_sub += 1
        pts = [dom[i] for i in S]
        if dd(p, pts, [w[i] for i in S]) == 0:
            pairs = sum(1 for x in pts if anti[x] in pts) // 2
            strata[pairs] = strata.get(pairs, 0) + 1
            cutset.add(S)
    assert n_sub == comb(s, r), f"work counter: {tag} r-subsets"
    if rung_pins:
        vs = vanish.VsSpace(p, s, k)
        lib = list(vs.strata_counts(vs.syndrome(w)))
        assert [strata.get(l, 0) for l in range(len(lib))] == lib, \
            f"{tag}: G1 strata vs library"

    # dictionary convention
    vsx = vanish.VsSpace(p, s, k)
    b = list(map(int, vsx.syndrome(w)))
    Sx = random.sample(dom, r)
    Sbar = [x for x in dom if x not in Sx]
    e = esym_vals(p, Sbar)
    d0 = dd(p, Sx, [w[idx[x]] for x in Sx])
    plain = sum(b[j] * e[j] for j in range(s - r + 1)) % p
    alt = sum(b[j] * ((-1) ** j) * e[j] for j in range(s - r + 1)) % p
    assert d0 in (plain, alt), f"{tag}: convention pin"
    sign = 1 if d0 == plain else -1
    bp = [sign ** j * b[j] % p for j in range(len(b))]
    if out is not None:
        out.update(p=p, s=s, k=k, w=list(w), strata=dict(strata),
                   b=list(b), d0=d0, e=list(e))

    # joint counts at complement-full-slot size lp
    def joint_count(lp, h):
        J = 0
        for Y in combinations(dom_h, lp):
            eY = esym_vals(p, list(Y))
            ok = True
            for j in range(h + 1):
                acc = 0
                for m in range(len(eY)):
                    if 2 * m + j <= s - r:
                        acc = (acc + (-1) ** m * bp[2 * m + j] * eY[m]) % p
                if acc:
                    ok = False
                    break
            J += ok
        return J

    report = {}
    for ell in sorted(strata):
        h = r - 2 * ell
        lp = half + ell - r                    # full slots of the complement
        if lp < 0:
            continue
        Jp = joint_count(lp, h)
        corrected = 2 ** max(h - 1, 0) * (
            comb(half, lp) * comb(half - lp, h) + Jp * comb(half - lp, h))
        stated = 2 ** max(h - 1, 0) * (
            comb(half, ell) * comb(half - ell, h)
            + joint_count(ell, h) * comb(half - ell, ell)) \
            if ell != lp else corrected
        assert strata[ell] <= corrected, \
            f"{tag}: G2/G3 corrected bound fails at l={ell}"
        report[ell] = (strata[ell], corrected,
                       "same" if ell == lp else
                       ("holds" if strata[ell] <= stated else "FAILS"))
    print(f"  {tag}: strata {dict(sorted(strata.items()))}; "
          f"per-l (count, corrected bound, stated-form): {report}")
    return report


def main():
    p = 65537
    top = list(map(int, vanish.top_word(p, 16, 8, 12)))
    rep_top = analyze(p, 16, 7, top, "rung p65537 top", rung_pins=True)
    rep_w18 = analyze(p, 16, 7, W18, "rung p65537 W18", rung_pins=True)
    art = {}
    rep_97 = analyze(97, 16, 7, [random.randrange(97) for _ in range(16)],
                     "rung p97 rand", rung_pins=True, out=art)
    assert sum(v[0] for v in rep_top.values()) == 810, \
        "work counter: rung top cut (=810)"
    for tag, rep in (("W18", rep_w18), ("p97", rep_97)):
        assert sum(v[0] for v in rep.values()) >= 1, \
            f"work counter: rung {tag} cut population"

    # off-rung probe: (16,5), r = 6 != s/2. At p = 65537 a random cut
    # is empty w.h.p. (C(16,6)/p < 1), so the large-prime leg PLANTS
    # members: values on S0/S1 drawn from degree <= k-1 polynomials,
    # S0 with one antipodal pair (stratum l=1), S1 with none (l=0).
    stated_ok = True
    wr = [random.randrange(97) for _ in range(16)]
    rep = analyze(97, 16, 5, wr, "OFF-RUNG (16,5) p97 rand")
    stated_ok &= all(v[2] != "FAILS" for v in rep.values())
    assert sum(v[0] for v in rep.values()) >= 1, \
        "work counter: off-rung p97 population"
    pp = 65537
    domp = list(vanish.subgroup(pp, 16))
    S0 = [0, 8, 1, 2, 3, 4]      # contains the antipodal pair (0, 8)
    S1 = [5, 6, 7, 9, 10, 11]    # antipode-free
    wp = [random.randrange(pp) for _ in range(16)]
    for Spl in (S0, S1):
        q = [random.randrange(pp) for _ in range(5)]
        for i in Spl:
            wp[i] = sum(c * pow(domp[i], j, pp)
                        for j, c in enumerate(q)) % pp
    rep = analyze(pp, 16, 5, wp, "OFF-RUNG (16,5) p65537 PLANTED")
    stated_ok &= all(v[2] != "FAILS" for v in rep.values())
    assert rep.get(0, (0,))[0] >= 1 and rep.get(1, (0,))[0] >= 1, \
        "work counter: planted off-rung strata l=0 AND l=1 populated"
    print(f"  off-rung finding: notes' displayed form "
          f"{'also holds on this sample' if stated_ok else 'FAILS off the rung'}"
          f" (complement full-slot count l' = s/2 + l - r != l there)")

    # M: mutation controls on the p97 rung artifacts
    pm, sm, km = art["p"], art["s"], art["k"]
    vsm = vanish.VsSpace(pm, sm, km)
    w_bad = list(art["w"])
    w_bad[0] = (w_bad[0] + 1) % pm
    lib_bad = [int(v) for v in vsm.strata_counts(vsm.syndrome(w_bad))]
    direct = [art["strata"].get(l, 0) for l in range(len(lib_bad))]
    assert direct != lib_bad, "M: corrupted word not caught by G1"
    b_bad = list(art["b"])
    b_bad[0] = (b_bad[0] + 1) % pm
    e, nsr = art["e"], sm - km
    plain_b = sum(b_bad[j] * e[j] for j in range(nsr)) % pm
    alt_b = sum(b_bad[j] * ((-1) ** j) * e[j] for j in range(nsr)) % pm
    assert art["d0"] not in (plain_b, alt_b), \
        "M: corrupted syndrome passes the convention pin"
    print("  M: mutation controls live (corrupted word and corrupted "
          "syndrome both rejected)")
    print("gate_cut_general: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
