#!/usr/bin/env python3
"""Stage 24 — the SH -> stratified-rung-cut reduction, verified end to end
(2026-07-22; companion to notes/proximity_clean/SH-REDUCTION-2026-07-22.md).

Chain verified on odd-cell extremals at (16,7,9), two primes:

  L0  ownership: Z(b) = disjoint union over the RUNG list Lambda_8 of the
      8-subsets of agreement sets (|Z| = sum C(t_f, 8)).
  T1  stratified bound: #{f in Lambda_9 : F(f)=F} <= Z^(F)/C(9-2F, 8-2F)
      for each deficit class F < 4.
  T2  master inequality: fiber-rich classes (F >= 4) <= |J_4|.
  T3  deficit-1 pencil dictionary: (3,3)-codewords are rich level sets of
      the derived words psi_Y, reconstructed exactly from (Y, alpha).
  T3iv stratum identity: Z^(3) = sum over 56 cores of non-antipodal
      psi_Y-collision pairs.

PINNED RESULTS:
  p = 65537:  L = 18, profile {9:16, 10:2}, classes
      {(3,3):16, (5,0):2}; L_8 = 188, |Z| = 404, strata {1:48, 2:164,
      3:180, 4:12}; |J_4| = 4; identity 180 = 180 (44 cores).
  p = 97 (200-seed best): L = 14, all-9 profile, classes
      {(1,7):4, (2,5):4, (3,3):5, (4,1):1}; |Z| = 280, strata
      {0:8, 1:77, 2:125, 3:69, 4:1}; |J_4| = 1; identity 69 = 69.
      (Note: 14 < 18 — the odd-cell extremal is p-sensitive or 97 is
      under-converged; open probe.)


V2 PORT (2026-08-02): the chain's v2 homes -- L0 = dict:ownership read
at the rung; T1 = desc:cutcount (canonical-subset charge per stratum);
T2 = the V1 MASTER's fiber-rich charge, retained here as the record
behind the correction remark desc:v1-master (the v2 coverage-split
master is gated by gate_desc_master); T3 = desc:pencil +
desc:derivedformula + desc:pencilagree; T3iv = desc:stratumid. The
pencil-charge theorem desc:pencilcharge is instantiated directly by
gate_desc_master's middle-range check D.

M (mutation): a corrupted agreement multiset breaks L0's ownership
count; a corrupted pencil parameter (alpha + 1) breaks T3's
reconstruction. Hardened standard.
"""

GATE = {
    "labels": ["desc:pencil", "desc:derived", "desc:derivedformula",
               "desc:pencilagree", "desc:stratumid", "desc:cutcount",
               "desc:pencilcharge"],
    "notes": "v2 ch.4 secs 4.3/4.5 (pencils, derived words, stratum identities)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": ["vanish"],
    "supersedes": ["landscape/verify_sh_reduction.py (stage 24)",
                   "suite/s18_sh_reduction.py"],
    "regenerate": "python3 gates/ch4_descent/gate_desc_pencils.py",
}
import sys
import time
from collections import Counter
from itertools import combinations
from math import comb

import numpy as np
import vanish

# The two odd-cell extremals, pinned as found (optimize_pencil is not
# seed-deterministic across runs, so the discovered words are constants;
# re-finding them is a search, not a replay).
W18 = [14274, 45571, 60798, 30803, 16774, 53622, 23957, 63873,
       57198, 44950, 44028, 28126, 25267, 3166, 17634, 55356]   # p = 65537
W14 = [1, 15, 66, 42, 79, 79, 29, 61, 94, 31, 9, 38, 52, 21, 32, 93]  # p = 97


def verify(p, dom, w, expect_L=None, expect_Z=None):
    n = 16
    inv = lambda a: pow(a % p, p - 2, p)
    ok_all = True

    def check(label, ok):
        nonlocal ok_all
        ok_all &= ok
        print(f"  {label}: {'PASS' if ok else 'FAIL'}")

    assert all(dom[(i + 8) % n] == (p - dom[i]) % p for i in range(n))

    members = np.asarray(vanish.list_decode(p, dom, 7, w, 9)).astype(np.int64)
    masks = members == np.array(w, dtype=np.int64)[None, :]
    agree = masks.sum(axis=1)
    classes = Counter()
    cw = []
    for i, mask in enumerate(masks):
        F = sum(1 for j in range(8) if mask[j] and mask[j + 8])
        cw.append((i, F, int(mask.sum()) - 2 * F, mask))
        classes[(F, int(mask.sum()) - 2 * F)] += 1
    print(f"  L = {len(members)}, profile {dict(sorted(Counter(agree.tolist()).items()))}, "
          f"classes {dict(sorted(classes.items()))}")
    if expect_L is not None:
        assert len(members) == expect_L, "work counter: pinned list size"

    # cut and strata
    dinv = [[inv(dom[i] - dom[j]) if i != j else 0 for j in range(n)]
            for i in range(n)]
    Z = []
    n_sub8 = 0
    for S in combinations(range(n), 8):
        n_sub8 += 1
        tot = 0
        for x in S:
            c = w[x]
            for x2 in S:
                if x2 != x:
                    c = c * dinv[x][x2] % p
            tot = (tot + c) % p
        if tot == 0:
            Z.append(S)
    assert n_sub8 == comb(n, 8), "work counter: 8-subsets"
    if expect_Z is not None:
        assert len(Z) == expect_Z, "work counter: pinned cut size"
    Z_set = set(Z)
    npairs = lambda S: sum(1 for i in S if i < 8 and (i + 8) in set(S))
    strata = Counter(npairs(S) for S in Z)

    # L0: rung-level ownership
    m8 = np.asarray(vanish.list_decode(p, dom, 7, w, 8)).astype(np.int64)
    a8 = (m8 == np.array(w, dtype=np.int64)[None, :]).sum(axis=1)
    check(f"L0 |Z| = {len(Z)} = sum C(t_f,8) over Lambda_8 (L_8 = {len(m8)})",
          len(Z) == sum(comb(int(a), 8) for a in a8.tolist()))

    # T1: stratified bounds
    ok = True
    for F in range(4):
        cls = sum(v for (Ff, _), v in classes.items() if Ff == F)
        ok &= cls <= strata.get(F, 0) / comb(9 - 2 * F, 8 - 2 * F) + 1e-9
    check(f"T1 stratified bounds, strata {dict(sorted(strata.items()))}", ok)

    # folded data
    sq = [dom[i] * dom[i] % p for i in range(8)]
    we = [(w[i] + w[i + 8]) * inv(2) % p for i in range(8)]
    wo = [(w[i] - w[i + 8]) * inv(2 * dom[i]) % p for i in range(8)]

    def lag(xs, ys, x):
        tot = 0
        for i, xi in enumerate(xs):
            c = ys[i]
            for j, xj in enumerate(xs):
                if j != i:
                    c = c * (x - xj) % p * inv(xi - xj) % p
            tot = (tot + c) % p
        return tot

    # T2: |J_4| bounds the fiber-rich classes
    J = set()
    n_core4 = 0
    for Yi in combinations(range(8), 4):
        n_core4 += 1
        Y = [sq[i] for i in Yi]
        if lag(Y[:3], [wo[i] for i in Yi[:3]], Y[3]) != wo[Yi[3]]:
            continue
        J.add((tuple(lag(Y, [we[i] for i in Yi], v) for v in sq),
               tuple(lag(Y[:3], [wo[i] for i in Yi[:3]], v) for v in sq)))
    assert n_core4 == comb(8, 4), "work counter: 4-cores"
    rich = sum(v for (Ff, _), v in classes.items() if Ff >= 4)
    check(f"T2 fiber-rich {rich} <= |J_4| = {len(J)}", rich <= len(J))

    # T3: pencil dictionary + stratum identity
    def psi(Yi):
        Y = [sq[i] for i in Yi]
        out = {}
        for xi in range(n):
            if xi % 8 in Yi:
                continue
            yi = sq[xi % 8]
            gY = lag(Y, [we[i] for i in Yi], yi)
            hY = lag(Y, [wo[i] for i in Yi], yi)
            VY = 1
            for yv in Y:
                VY = VY * (yi - yv) % p
            out[xi] = (w[xi] - gY - dom[xi] * hY) % p * inv(VY) % p
        return out

    ok = True
    first33 = None
    for i, F, Sg, mask in cw:
        if (F, Sg) != (3, 3):
            continue
        Yi = tuple(sorted(j for j in range(8) if mask[j] and mask[j + 8]))
        sing = [j for j in range(n) if mask[j] and not mask[(j + 8) % n]]
        ps = psi(Yi)
        vals = {ps[x] for x in sing}
        ok &= len(vals) == 1
        if len(vals) == 1:
            alpha = vals.pop()
            Y = [sq[j] for j in Yi]
            rec = []
            for xi in range(n):
                yi = sq[xi % 8]
                gY = lag(Y, [we[j] for j in Yi], yi)
                hY = lag(Y, [wo[j] for j in Yi], yi)
                VY = 1
                for yv in Y:
                    VY = VY * (yi - yv) % p
                rec.append((gY + alpha * VY + dom[xi] * hY) % p)
            ok &= rec == [int(v) % p for v in members[i]]
            if first33 is None:
                first33 = (i, Yi, alpha)
    check("T3 (3,3) dictionary (level sets + reconstruction)", ok)

    coll = 0
    n_core3 = 0
    for Yi in combinations(range(8), 3):
        n_core3 += 1
        ps = psi(Yi)
        for a, b in combinations(sorted(ps), 2):
            if (a % 8) != (b % 8) and ps[a] == ps[b]:
                coll += 1
    check(f"T3iv identity Z^(3) = {strata.get(3, 0)} = sum collisions = {coll}",
          strata.get(3, 0) == coll)
    assert n_core3 == comb(8, 3), "work counter: 3-cores"

    # M: mutation controls
    a_bad = [int(a) for a in a8.tolist()]
    a_bad[0] += 1
    assert len(Z) != sum(comb(a, 8) for a in a_bad), \
        "M: corrupted agreement multiset not caught by L0"
    assert first33 is not None, "M: no (3,3) member to corrupt"
    i0, Yi, alpha = first33
    Y = [sq[j] for j in Yi]
    rec_bad = []
    for xi in range(n):
        yi = sq[xi % 8]
        gY = lag(Y, [we[j] for j in Yi], yi)
        hY = lag(Y, [wo[j] for j in Yi], yi)
        VY = 1
        for yv in Y:
            VY = VY * (yi - yv) % p
        rec_bad.append((gY + (alpha + 1) * VY + dom[xi] * hY) % p)
    assert rec_bad != [int(v) % p for v in members[i0]], \
        "M: corrupted pencil parameter not caught by T3 reconstruction"
    print("  M: mutation controls live (corrupted agreement multiset and "
          "corrupted pencil parameter both rejected)")
    return ok_all


def main():
    t0 = time.time()
    ok = True
    print("p = 65537 (the pinned odd-cell 18-word):")
    ok &= verify(65537, list(vanish.subgroup(65537, 16)), W18,
                 expect_L=18, expect_Z=404)

    print("p = 97 (the pinned 14-word):")
    ok &= verify(97, list(vanish.subgroup(97, 16)), W14,
                 expect_L=14, expect_Z=280)

    print(f"\n{'ALL PASS' if ok else 'FAILURES PRESENT'} ({time.time()-t0:.0f}s)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
