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
     the mathematics at the rung.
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

random.seed(31)
assert [int(v) for v in vanish.e_syms(97, [[3, 5, 7]])[0]] == [1, 15, 71, 8]

W18 = [14274, 45571, 60798, 30803, 16774, 53622, 23957, 63873,
       57198, 44950, 44028, 28126, 25267, 3166, 17634, 55356]


def esym_vals(p, pts):
    """Elementary symmetric vector via vanish.e_syms (library primary);
    the pure-python mirror lives in gate_dict_dictionary, whose purpose
    is the independent-arithmetic cross-check."""
    if not pts:
        return [1]
    return [int(v) for v in vanish.e_syms(p, [list(pts)])[0]]


def dd(p, xs, ys):
    acc = 0
    for i, xi in enumerate(xs):
        den = 1
        for j, xj in enumerate(xs):
            if j != i:
                den = den * ((xi - xj) % p) % p
        acc = (acc + ys[i] * pow(den, p - 2, p)) % p
    return acc


def analyze(p, s, k, w, tag, rung_pins=False):
    r = k + 1
    half = s // 2
    dom = list(vanish.subgroup(p, s))
    dom_h = list(vanish.subgroup(p, half))
    idx = {x: i for i, x in enumerate(dom)}
    anti = {x: (p - x) % p for x in dom}

    # strata by direct enumeration
    strata = {}
    cutset = set()
    for S in combinations(range(s), r):
        pts = [dom[i] for i in S]
        if dd(p, pts, [w[i] for i in S]) == 0:
            pairs = sum(1 for x in pts if anti[x] in pts) // 2
            strata[pairs] = strata.get(pairs, 0) + 1
            cutset.add(S)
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
    sign = 1 if d0 == plain else -1
    bp = [sign ** j * b[j] % p for j in range(len(b))]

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
    analyze(p, 16, 7, top, "rung p65537 top", rung_pins=True)
    analyze(p, 16, 7, W18, "rung p65537 W18", rung_pins=True)
    analyze(97, 16, 7, [random.randrange(97) for _ in range(16)],
            "rung p97 rand", rung_pins=True)

    # off-rung probe: (16,5), r = 6 != s/2
    stated_ok = True
    for ptag, pp in (("p97", 97), ("p65537", 65537)):
        wr = [random.randrange(pp) for _ in range(16)]
        rep = analyze(pp, 16, 5, wr, f"OFF-RUNG (16,5) {ptag} rand")
        stated_ok &= all(v[2] != "FAILS" for v in rep.values())
    print(f"  off-rung finding: notes' displayed form "
          f"{'also holds on this sample' if stated_ok else 'FAILS off the rung'}"
          f" (complement full-slot count l' = s/2 + l - r != l there)")
    print("gate_cut_general: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
