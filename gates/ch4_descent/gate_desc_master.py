#!/usr/bin/env python3
r"""Gate: the v2 master inequality and the small-level form, instantiated
(streamlined notes v2, ch. 4 sec 4.6: desc:master, desc:smallform).

THEORY CHECKPOINT. The v2 master is the coverage-split form -- deep
classes (l >= l* = ceil((n+k-1)/3)) descend through the injection and
anti-squaring; middle classes (kod <= l < l*) are charged through cores
to the derived-family counts; low classes (l < kod) are charged through
canonical subsets to the cut strata. This form CORRECTED the v1 master
(the notes carry desc:v1-master as a correction remark), and only the
v1 form was ever machine-checked (stage 24 / s18's T2). This gate
instantiates every link of the v2 proof at fully enumerated cells:

  A  partition: the list splits by pair count; classes below t - n
     are empty;
  B  injection (desc:inject): every deep member's channel halves
     agree with the channel words on its fiber set and appear in the
     decoded channel lists;
  C  the deep charge: |class_l| <= max(|Lam_l(w_ev)|, |Lam_l(w_od)|)
     for every l >= l*;
  D  the middle charge (desc:corecharge face): |class_l| <=
     (sum_Y N_Y(t)) / C(l, kod), with N_Y computed by direct pencil
     enumeration over all cores;
  E  the low charge (desc:cutcount face): |class_l| <=
     |Z^(l)(b)| / C(t-2l, r-2l), strata from vanish.VsSpace;
  F  the master total: |Lam_t| <= deep + middle + low as displayed in
     desc:master with the interface data instantiated by their true
     values;
  G  the small-level form (desc:smallform): |Lam_t| <= Z_odd +
     sum_{l <= kod} |Z^(l)(b)| / C(t-2l, r-2l), with Z_odd the odd
     channel's rung cut counted by divided differences.
  M  (mutation): a corrupted list member (one coordinate of a paired
     fiber) breaks B's channel agreement AND falls out of the decoded
     channel list -- the injection predicate rejects it.

Hardened standard.

Cells: (16,7,9) at p = 65537 (the pinned 18-word extremal, profile
{9:16, 10:2}; the theorem top word (vanish.top_word, maximal class c = 12) at
t = 8 with L = 810 and t = 9 with L = 0; two random words) and
p = 97 (the pinned 14-word; the top word, accident-immune at 810;
two random words).
Word pins from stage 24. s = 32 cells belong to the GPU scale tier
(decode_gpu; plumbing pending first pod validation) -- the baseline
tier above is complete on CPU.
"""

GATE = {
    "labels": ["desc:master", "desc:smallform", "desc:inject",
               "desc:counting"],
    "notes": "v2 ch.4 sec 4.6 (The Step, Assembled)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": ["vanish.list_decode", "vanish.VsSpace"],
    "supersedes": ["landscape/verify_sh_reduction.py (T2, the v1 master layer)"],
    "scale": "gpu-minutes: s=32 cells, pending pod validation",
    "regenerate": "python3 gates/ch4_descent/gate_desc_master.py",
}

import random
import sys
from itertools import combinations
from math import comb

import vanish
import sys as _s, os as _o
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
from _lib import channels as _channels, interp_eval, dd as leading_dd

def channels(p, dom16, w):
    return _channels(p, dom16, w)

random.seed(41)

W18 = [14274, 45571, 60798, 30803, 16774, 53622, 23957, 63873,
       57198, 44950, 44028, 28126, 25267, 3166, 17634, 55356]   # p = 65537
W14 = [1, 15, 66, 42, 79, 79, 29, 61, 94, 31, 9, 38, 52, 21, 32, 93]  # 97

S, K = 16, 7
N, KEV, KOD, R = 8, 4, 3, 8
LSTAR = (N + K - 1 + 2) // 3          # ceil(14/3) = 5


def run_cell(p, w, t, expect_L=None, tag=""):
    dom16 = list(vanish.subgroup(p, 16))
    dom8 = list(vanish.subgroup(p, 8))
    assert dom8 == [dom16[2 * j % 16] for j in range(8)], "domain order"
    wev, wod = channels(p, dom16, w)

    members = [list(map(int, f)) for f in vanish.list_decode(p, dom16, K, w, t)]
    if expect_L is not None:
        assert len(members) == expect_L, f"{tag}: L={len(members)} != {expect_L}"

    # A: partition by pair count
    classes = {}
    for f in members:
        A = {i for i in range(16) if f[i] == w[i]}
        ell = sum(1 for j in range(8) if j in A and j + 8 in A)
        assert ell >= t - N or len(A) < t, f"{tag}: class below t-n populated"
        classes.setdefault(ell, []).append((f, A))
    assert sum(len(c) for c in classes.values()) == len(members), \
        f"{tag}: work counter: partition"

    # channel lists per needed ell
    def chan_list(kdim, wch, ell):
        return {tuple(map(int, g))
                for g in vanish.list_decode(p, dom8, kdim, wch, ell)}

    deep_bound = 0
    for ell in range(LSTAR, N + 1):
        Lev = chan_list(KEV, wev, ell)
        Lod = chan_list(KOD, wod, ell)
        term = max(len(Lev), len(Lod))
        deep_bound += term
        cls = classes.get(ell, [])
        # B: injection for the members of this class
        for f, A in cls:
            fev, fod = channels(p, dom16, f)
            Yf = [j for j in range(8) if j in A and j + 8 in A]
            for j in Yf:
                assert fev[j] == wev[j] and fod[j] == wod[j], \
                    f"{tag}: B channel agreement fails"
            assert tuple(fev) in Lev and tuple(fod) in Lod, \
                f"{tag}: B injection image missing"
        # C: the deep charge
        assert len(cls) <= term, f"{tag}: C deep class l={ell}"

    # D: the middle charge -- pencil enumeration over all cores
    Db = 0
    a = t - 2 * KOD
    n_cores = 0
    for Y in combinations(range(8), KOD):
        n_cores += 1
        ys = [dom8[j] for j in Y]
        avail = [i for i in range(16) if dom16[2 * i % 16] not in ys]
        buckets = {}
        for i in avail:
            x = dom16[i]
            u = x * x % p
            g = interp_eval(p, ys, [wev[j] for j in Y], u)
            h = interp_eval(p, ys, [wod[j] for j in Y], u)
            V = 1
            for y in ys:
                V = V * ((u - y) % p) % p
            alpha = (w[i] - g - x * h) % p * pow(V, p - 2, p) % p
            buckets[alpha] = buckets.get(alpha, 0) + 1
        Db += sum(1 for c in buckets.values() if c >= a)
    assert n_cores == comb(8, KOD), f"{tag}: work counter: cores"
    middle_bound = 0
    for ell in range(KOD, LSTAR):
        term = Db / comb(ell, KOD)
        middle_bound += term
        assert len(classes.get(ell, [])) <= term + 1e-9, \
            f"{tag}: D middle class l={ell}"

    # E: the low charge -- cut strata
    vs = vanish.VsSpace(p, 16, K)
    strata = vs.strata_counts(vs.syndrome(w))
    low_bound = 0.0
    for ell in range(max(0, t - N), KOD):
        term = strata[ell] / comb(t - 2 * ell, R - 2 * ell)
        low_bound += term
        assert len(classes.get(ell, [])) <= term + 1e-9, \
            f"{tag}: E low class l={ell}"

    # F: the master total
    total = deep_bound + middle_bound + low_bound
    assert len(members) <= total + 1e-9, \
        f"{tag}: F MASTER VIOLATED {len(members)} > {total}"

    # G: the small-level form
    z_odd = n_odd_sub = 0
    for Ssub in combinations(range(8), KEV):
        n_odd_sub += 1
        if leading_dd(p, [dom8[j] for j in Ssub],
                      [wod[j] for j in Ssub]) == 0:
            z_odd += 1
    assert n_odd_sub == comb(8, KEV), f"{tag}: work counter: odd-rung subsets"
    small = z_odd + sum(strata[ell] / comb(t - 2 * ell, R - 2 * ell)
                        for ell in range(max(0, t - N), KOD + 1))
    assert len(members) <= small + 1e-9, \
        f"{tag}: G SMALLFORM VIOLATED {len(members)} > {small}"

    prof = {ell: len(cls) for ell, cls in sorted(classes.items())}
    print(f"  {tag}: L={len(members)} classes={prof} | master: "
          f"deep={deep_bound} mid={middle_bound:.1f} low={low_bound:.1f} "
          f"(total {total:.1f}) | smallform: Z_odd={z_odd} "
          f"bound={small:.1f}")


def main():
    n_cells = 0
    p = 65537
    top = list(map(int, vanish.top_word(p, 16, 8, 12)))
    run_cell(p, W18, 9, expect_L=18, tag="p65537 W18 t=9"); n_cells += 1
    run_cell(p, top, 8, expect_L=810, tag="p65537 top t=8"); n_cells += 1
    run_cell(p, top, 9, expect_L=0, tag="p65537 top t=9"); n_cells += 1
    for i in range(2):
        run_cell(p, [random.randrange(p) for _ in range(16)], 9,
                 tag=f"p65537 rand{i} t=9")
        n_cells += 1
    p = 97
    top = list(map(int, vanish.top_word(p, 16, 8, 12)))
    run_cell(p, W14, 9, expect_L=14, tag="p97 W14 t=9"); n_cells += 1
    run_cell(p, top, 8, expect_L=810, tag="p97 top t=8 (accident-immune)")
    n_cells += 1
    for i in range(2):
        run_cell(p, [random.randrange(p) for _ in range(16)], 9,
                 tag=f"p97 rand{i} t=9")
        n_cells += 1
    assert n_cells == 9, "work counter: cells"

    # M: mutation controls (cheap cell, p = 97)
    dom16 = list(vanish.subgroup(p, 16))
    dom8 = list(vanish.subgroup(p, 8))
    wev, wod = channels(p, dom16, W14)
    members = [list(map(int, f))
               for f in vanish.list_decode(p, dom16, K, W14, 9)]
    best = None
    for f in members:
        A = {i for i in range(16) if f[i] == W14[i]}
        Yf = [j for j in range(8) if j in A and j + 8 in A]
        if best is None or len(Yf) > len(best[1]):
            best = (f, Yf)
    f, Yf = best
    assert len(Yf) >= KEV, "M: no deep-paired member to corrupt"
    j = Yf[0]
    f_bad = list(f)
    f_bad[j] = (f_bad[j] + 1) % p
    fev, fod = channels(p, dom16, f_bad)
    assert not (fev[j] == wev[j] and fod[j] == wod[j]), \
        "M: corrupted member passes B's channel agreement"
    Lev = {tuple(map(int, g))
           for g in vanish.list_decode(p, dom8, KEV, wev, len(Yf))}
    assert tuple(fev) not in Lev, \
        "M: corrupted member's even channel still in the decoded list"
    print("  M: mutation controls live (corrupted member fails B's "
          "channel agreement and B's injection image)")
    print("gate_desc_master: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
