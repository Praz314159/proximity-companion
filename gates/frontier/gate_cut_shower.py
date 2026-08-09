"""Gate: the shower assembly of the general cut bound + the window
form of jointness (issue #61, 2026-08-09).

THE REPAIR. The verdict run (FRONTIER-cc) assembled the strata
per-class, |Lam_t^(l)| <= |Z^(l)|/C(t-2l, r-2l), and lost to
trivial ownership: the stratified divisor forgets that a member
owns cut elements across ALL strata. The shower bound
(dict:ownership) keeps the full divisor:

    |Lam_t(w)| <= |Z(b)| / C(t, r),      r = k + 1,

and the cut is bounded stratum-by-stratum where the STRATA live:

    |Z(b)| <= sum_{l=0}^{kod} 2^{h-1} (N^(l) + J_l(b) C(s/2-l, h))
              + Z^(top),                 h = r - 2l,

with cut:general supplying each stratum and the top stratum
(l = r/2, h = 0, sections trivial) counted exactly by its own
membership condition beta_0(Y) = 0.

LEMMA W (window form of jointness). Let B(z) = sum_n b_n z^n be
the syndrome polynomial and M_Y(z) = prod_{y in Y} (z^2 - y).
Then, for |Y| = l and h = r - 2l,

    Y is joint for b   <=>   [z^w] (B M_Y) = 0  for all
                             w in [2l, 2l + h] = [2l, r].

Proof: B(z) prod_y (1 - y z^{-2}) = sum_j z^j sum_m (-1)^m
e_m(Y) b_{2m+j}, so the z^j-coefficient is beta_j(Y) for j >= 0;
multiplying by z^{2l} shifts: beta_j(Y) = [z^{2l+j}](B M_Y), and
jointness is beta_0 = ... = beta_h = 0.

COROLLARY K (kernel compression). M_Y is an EVEN monic polynomial
of degree 2l whose coefficients are the signed elementary
symmetrics of Y. Jointness places its coefficient vector in the
linear kernel K_B(l) = {even M, deg <= 2l : [z^w](MB) = 0, w in
[2l, r]} — l + 1 unknowns against h + 1 conditions, so
generically dim K_B(l) = max(0, (l+1) - (h+1)) and

    J_l(b) <= #{ l-subsets Y of mu_{s/2} : e-vector(Y) in K_B(l) },

a cloud-cut count. At (32,15), generic dim = max(0, 3l - 16) = 0
for l <= 5: five of the eight strata have joint count ZERO for
every word with a generic window matrix, and the sup over words
of the remaining cloud-cut counts is an L_q-layer quantity at
level s/2 — the word-free residue, stated exactly.

TOP STRATUM. At l = r/2 (rung r = s/2) membership is
beta_0(Y) = 0 with Y the missed slots. The gate tests the
identification of this cut with the odd-channel rung cut {Y :
dd(Y, w_od) = 0} SET-EQUAL, which is what lets B_mult word-free
it (sup = max GS class = 810 at level 16, kod 7).

The gate: (16,7) exhaustive legs [cut enumerated, strata pinned,
Lemma W checked at every (l, Y), stratum bounds with exact J,
top-stratum set identity, shower assembly vs true list sizes];
(32,15) legs [J_l(b) exact for l <= 8 via both direct and window
forms, kernel dims d_B(l) vs generic, top-stratum set identity,
sampled-configuration dichotomy for l in {5,6,7}, and the
CERTIFIED CURVE at t in [17,21]: shower assembly under measured
J vs trivial ownership vs the measured-extremal reference].
Mutation: a corrupted syndrome entry must break the window/direct
jointness agreement.
"""

GATE = {
    "labels": ["cut:window", "cut:shower-assembly", "cut:topstratum"],
    "notes": "issue #61 — the l'-corrected occupancy assembly; "
             "J compressed to cloud-cut counts (word-free residue)",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish.VsSpace"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_cut_shower.py",
}

import random
import time
from itertools import combinations
from math import comb
import numpy as np
import vanish

t0 = time.time()
checks = []
random.seed(61)


def check(msg, ok):
    checks.append(ok)
    print(("  PASS  " if ok else "  FAIL  ") + msg)


def dd(p, xs, ys):
    tot = 0
    for i, xi in enumerate(xs):
        c = ys[i]
        for j, xj in enumerate(xs):
            if j != i:
                c = c * pow((xi - xj) % p, p - 2, p) % p
        tot = (tot + c) % p
    return tot


def esym(p, xs):
    e = [1]
    for x in xs:
        e = [(e[m] if m < len(e) else 0) + (x * e[m - 1] if m >= 1 else 0)
             for m in range(len(e) + 1)]
        e = [v % p for v in e]
    return e


def syndrome(p, s, k, w):
    """b in the signless-pairing convention of the dictionary,
    convention-pinned as in gate_cut_general."""
    vs = vanish.VsSpace(p, s, k)
    b = [int(v) for v in vs.syndrome(w)]
    dom = [int(x) for x in vanish.subgroup(p, s)]
    r = k + 1
    Sx = random.sample(range(s), r)
    Sbar = [dom[i] for i in range(s) if i not in Sx]
    e = esym(p, Sbar)
    d0 = dd(p, [dom[i] for i in Sx], [w[i] for i in Sx])
    plain = sum(b[j] * e[j] for j in range(s - r + 1)) % p
    alt = sum(b[j] * ((-1) ** j) * e[j] for j in range(s - r + 1)) % p
    assert d0 in (plain, alt), "convention pin"
    sign = 1 if d0 == plain else -1
    return [sign ** j * b[j] % p for j in range(len(b))]


def beta(p, bp, Y_e, j):
    acc = 0
    for m in range(len(Y_e)):
        if 2 * m + j < len(bp):
            acc = (acc + (-1) ** m * bp[2 * m + j] * Y_e[m]) % p
    return acc


def joint_direct(p, bp, Yv, h):
    Y_e = esym(p, Yv)
    return all(beta(p, bp, Y_e, j) == 0 for j in range(h + 1))


def joint_window(p, bp, Yv, ell, r):
    # coefficients of B * M_Y in the window [2l, r]
    MY = [1]
    for y in Yv:
        new = [0] * (len(MY) + 2)
        for m, c in enumerate(MY):
            new[m + 2] = (new[m + 2] + c) % p
            new[m] = (new[m] - y * c) % p
        MY = new
    for wdeg in range(2 * ell, r + 1):
        acc = 0
        for i, c in enumerate(MY):
            j = wdeg - i
            if 0 <= j < len(bp):
                acc = (acc + c * bp[j]) % p
        if acc:
            return False
    return True


def kernel_dim(p, bp, ell, r):
    """dim of even M, deg <= 2l, with [z^w](MB) = 0 on [2l, r]."""
    rows = []
    for wdeg in range(2 * ell, r + 1):
        row = []
        for i in range(0, 2 * ell + 1, 2):
            j = wdeg - i
            row.append(bp[j] if 0 <= j < len(bp) else 0)
        rows.append(row)
    A = np.array(rows, dtype=np.int64)
    ncols = A.shape[1]
    rank = 0
    A = A % p
    for col in range(ncols):
        piv = None
        for rr in range(rank, A.shape[0]):
            if A[rr, col] % p:
                piv = rr
                break
        if piv is None:
            continue
        A[[rank, piv]] = A[[piv, rank]]
        invp = pow(int(A[rank, col]), p - 2, p)
        A[rank] = A[rank] * invp % p
        for rr in range(A.shape[0]):
            if rr != rank and A[rr, col] % p:
                A[rr] = (A[rr] - A[rr, col] * A[rank]) % p
        rank += 1
    return ncols - rank


def channel_odd(p, s, w):
    dom = [int(x) for x in vanish.subgroup(p, s)]
    half = s // 2
    return [(w[i] - w[i + half]) * pow(2 * dom[i] % p, p - 2, p) % p
            for i in range(half)]


def word_battery(p, s, k):
    t = k + 1
    top = [int(x) % p for x in vanish.top_word(p, s, t, 0)]
    flip = list(top)
    flip[0] = (-flip[0]) % p
    flip[s // 2] = (-flip[s // 2]) % p
    spiked = list(top)
    spiked[0] = (spiked[0] - 4) % p
    spiked[s // 2] = (spiked[s // 2] + 4) % p
    rand = [random.randrange(p) for _ in range(s)]
    return [("top", top), ("flip", flip), ("spiked", spiked),
            ("rand", rand)]


# ------------------------------------------------------------------
# LEG 1: (16,7) exhaustive
# ------------------------------------------------------------------
for p in (65537, 97):
    s, k = 16, 7
    r, half = k + 1, s // 2
    dom = [int(x) for x in vanish.subgroup(p, s)]
    dom_h = [int(x) for x in vanish.subgroup(p, half)]
    anti = {x: (p - x) % p for x in dom}
    batt = word_battery(p, s, k)
    if p == 97:
        batt = [("rand", [random.randrange(p) for _ in range(s)])]
    print(f"\n=== (16,7) exhaustive, p = {p} ===")
    for name, w in batt:
        bp = syndrome(p, s, k, w)
        # exhaustive cut + strata
        strata = {}
        n_sub = 0
        for S in combinations(range(s), r):
            n_sub += 1
            pts = [dom[i] for i in S]
            if dd(p, pts, [w[i] for i in S]) == 0:
                pr = sum(1 for x in pts if anti[x] in pts) // 2
                strata[pr] = strata.get(pr, 0) + 1
        assert n_sub == comb(s, r)
        # Lemma W at every (l, Y) + exact J + stratum bounds
        okW, okB = True, True
        Js, kdims = {}, {}
        for ell in range(r // 2 + 1):
            h = r - 2 * ell
            J = 0
            for Yc in combinations(dom_h, ell):
                jd = joint_direct(p, bp, list(Yc), h)
                jw = joint_window(p, bp, list(Yc), ell, r)
                okW &= jd == jw
                J += jd
            Js[ell] = J
            kdims[ell] = kernel_dim(p, bp, ell, r)
            if ell < r // 2:
                bound = 2 ** (h - 1) * (comb(half, ell) * comb(half - ell, h)
                                        + J * comb(half - ell, h))
                okB &= strata.get(ell, 0) <= bound
        check(f"{name}: Lemma W direct == window at every (l,Y)", okW)
        check(f"{name}: stratum bounds l < r/2 hold (strata "
              f"{dict(sorted(strata.items()))}, J {Js})", okB)
        # top stratum: set identity with the odd-channel rung cut
        wod = channel_odd(p, s, w)
        odd_cut = {Yc for Yc in combinations(range(half), half // 2)
                   if dd(p, [dom_h[i] for i in Yc],
                         [wod[i] for i in Yc]) == 0}
        top_cut = {Yc for Yc in combinations(range(half), half // 2)
                   if joint_direct(p, bp, [dom_h[i] for i in Yc], 0)}
        top_comp = {tuple(sorted(set(range(half)) - set(Yc)))
                    for Yc in top_cut}
        check(f"{name}: top stratum ==(complement) odd rung cut "
              f"(|.| = {len(top_cut)}), count == stratum "
              f"{strata.get(r // 2, 0)}",
              top_comp == odd_cut and len(top_cut) == strata.get(r // 2, 0))
        # shower assembly vs truth
        assembly = sum(2 ** (r - 2 * ell - 1)
                       * (comb(half, ell) * comb(half - ell, r - 2 * ell)
                          + Js[ell] * comb(half - ell, r - 2 * ell))
                       for ell in range(r // 2)) + Js[r // 2]
        ok = True
        for t in range(r, r + 4):
            lst = vanish.list_decode(p, dom, k, w, t)
            ok &= len(lst) <= assembly / comb(t, r)
        check(f"{name}: shower assembly {assembly} covers true lists "
              f"(cut {sum(strata.values())}), kernel dims {kdims}", ok)

# mutation: corrupt one syndrome entry -> window/direct must disagree
p, s, k = 65537, 16, 7
r, half = k + 1, s // 2
dom_h = [int(x) for x in vanish.subgroup(p, half)]
w = word_battery(p, s, k)[0][1]
bp = syndrome(p, s, k, w)
bbad = list(bp)
bbad[2] = (bbad[2] + 1) % p
mut_diff = any(beta(p, bbad, esym(p, [dom_h[i] for i in Yc]), 0)
               != beta(p, bp, esym(p, [dom_h[i] for i in Yc]), 0)
               for Yc in combinations(range(half), 3))
check("mutation: corrupted syndrome shifts the folded functionals",
      mut_diff)

# ------------------------------------------------------------------
# LEG 2: (32,15) — J layer, kernel dims, top identity, curve
# ------------------------------------------------------------------
REF_EXTREMAL = {17: 564000, 18: 121000, 19: 40000, 20: 15000, 21: 7200}
for p in (65537, 97):
    s, k = 32, 15
    r, half = k + 1, s // 2
    dom = [int(x) for x in vanish.subgroup(p, s)]
    dom_h = [int(x) for x in vanish.subgroup(p, half)]
    batt = word_battery(p, s, k)
    if p == 97:
        batt = [("rand", [random.randrange(p) for _ in range(s)]),
                ("rand2", [random.randrange(p) for _ in range(s)])]
    print(f"\n=== (32,15), p = {p} ===")
    for name, w in batt:
        bp = syndrome(p, s, k, w)
        okW = True
        Js, kdims = {}, {}
        for ell in range(r // 2 + 1):
            h = r - 2 * ell
            J = 0
            for Yc in combinations(dom_h, ell):
                jd = joint_direct(p, bp, list(Yc), h)
                if jd != joint_window(p, bp, list(Yc), ell, r):
                    okW = False
                J += jd
            Js[ell] = J
            kdims[ell] = kernel_dim(p, bp, ell, r)
        check(f"{name}: Lemma W at every (l,Y), all strata", okW)
        gen = {ell: max(0, 3 * ell - 16) for ell in range(9)}
        print(f"        J {Js}")
        print(f"        kernel dims {kdims} (generic {gen})")
        check(f"{name}: J_l = 0 wherever kernel is trivial",
              all(Js[e] == 0 for e in range(9) if kdims[e] == 0))
        # top stratum set identity
        wod = channel_odd(p, s, w)
        odd_cut = {Yc for Yc in combinations(range(half), 8)
                   if dd(p, [dom_h[i] for i in Yc],
                         [wod[i] for i in Yc]) == 0}
        top_cut = {Yc for Yc in combinations(range(half), 8)
                   if joint_direct(p, bp, [dom_h[i] for i in Yc], 0)}
        top_comp = {tuple(sorted(set(range(half)) - set(Yc)))
                    for Yc in top_cut}
        check(f"{name}: top stratum ==(complement) odd rung cut "
              f"(|.| = {len(top_cut)})", top_comp == odd_cut)
        # sampled-configuration dichotomy, l in {5,6,7}
        okD = True
        for ell in (5, 6, 7):
            h = r - 2 * ell
            for _ in range(60):
                Yc = random.sample(range(half), ell)
                Yv = [dom_h[i] for i in Yc]
                rest = [i for i in range(half) if i not in Yc]
                H = random.sample(rest, h)
                xi = [dom[i] for i in H]      # reference points
                Y_e = esym(p, Yv)
                phis = [beta(p, bp, Y_e, j) for j in range(h + 1)]
                zeros = 0
                for m in range(2 ** h):
                    sect = [xi[i] if (m >> i) & 1 else (p - xi[i]) % p
                            for i in range(h)]
                    es = esym(p, sect)
                    v = sum(phis[j] * es[j] for j in range(h + 1)) % p
                    zeros += v == 0
                if any(phis):
                    okD &= zeros <= 2 ** (h - 1)
                else:
                    okD &= zeros == 2 ** h
        check(f"{name}: sampled dichotomy l in 5..7 (60 configs each)",
              okD)
        # the certified curve (p = 65537 leg only)
        if p != 65537:
            continue
        Nl = {ell: comb(half, ell) * comb(half - ell, r - 2 * ell)
              for ell in range(r // 2)}
        cut_meas = sum(2 ** (r - 2 * ell - 1)
                       * (Nl[ell] + Js[ell] * comb(half - ell, r - 2 * ell))
                       for ell in range(r // 2)) + Js[8]
        cut_wordfree_top = sum(2 ** (r - 2 * ell - 1) * Nl[ell]
                               for ell in range(r // 2)) + 810
        print(f"        cut bound: measured-J {cut_meas:,}; "
              f"J=0 ceiling + B_mult top {cut_wordfree_top:,}; "
              f"trivial C(32,16) = {comb(32, 16):,}")
        print("        t | shower(measured J) | trivial | extremal-ref")
        beats = 0
        for t in range(17, 22):
            sh = cut_meas / comb(t, r)
            tr = comb(32, 16) / comb(t, r)
            print(f"       {t:2d} | {sh:18,.0f} | {tr:11,.0f} | "
                  f"{REF_EXTREMAL[t]:11,}")
            beats += sh < tr
        check(f"{name}: shower beats trivial at {beats}/5 band points",
              beats == 5)

# ------------------------------------------------------------------
# LEG 3: THEOREM P (low-strata pencil) — planted verification +
# the unconditional word-free curve.
#
# THEOREM P. Fix b != 0 and a stratum l with 4l - 1 < r + 1 (at
# (32,15): l <= 4). Write B M_Y = P_low + z^{r+1} P_high per
# Lemma W (deg P_low, P_high <= 2l - 1; P_low != 0 always, since
# z^{r+1} | B M_Y is impossible for B != 0 of degree <= r). For
# any two joint Y, Y', the identity B M_Y M_{Y'} expanded both
# ways gives P_low M_{Y'} = P'_low M_Y EXACTLY (degrees <= 4l-1
# < r+1 admit no interference from the z^{r+1} parts), and
# likewise for the high parts. Hence rho = P_low/M_Y and sigma =
# P_high/M_Y are Y-independent; writing their reduced
# denominators' fiber values as Y_W (nonempty: V = 1 would force
# P_low = 0), every joint Y contains Y_W, and conversely every
# l-set containing Y_W is joint. So either J_l(b) = 0 or the
# joint sets are EXACTLY the pencil {Y : Y_W subseteq Y}:
#     J_l(b) = C(s/2 - v, l - v),  v = |Y_W| >= 1,
# and word-free J_l(b) <= C(s/2 - 1, l - 1).
#
# THE SPLIT: l <= (r+1-1)/4 -> pencil theorem; l in {5,6,7} ->
# trivial C(16, l) (2^{h-1} already small); l = 8 -> B_mult 810.
# Total word-free, no residue.
# ------------------------------------------------------------------
def polymul(p, a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                out[i + j] = (out[i + j] + ai * bj) % p
    return out


def polydivmod(p, a, b):
    a = list(a)
    db, lead = len(b) - 1, b[-1]
    il = pow(lead, p - 2, p)
    q = [0] * max(1, len(a) - db)
    for i in range(len(a) - 1, db - 1, -1):
        c = a[i] * il % p
        if c:
            q[i - db] = c
            for j, bj in enumerate(b):
                a[i - db + j] = (a[i - db + j] - c * bj) % p
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return q, a


p, s, k = 65537, 32, 15
r, half = k + 1, s // 2
dom = [int(x) for x in vanish.subgroup(p, s)]
dom_h = [int(x) for x in vanish.subgroup(p, half)]
vs = vanish.VsSpace(p, s, k)

# global sign of the pairing convention, and the syndrome matrix
w0 = [random.randrange(p) for _ in range(s)]
b_raw = [int(v) for v in vs.syndrome(w0)]
bp0 = syndrome(p, s, k, w0)
sign = 1 if bp0 == [v % p for v in b_raw] else -1
cols = []
for i in range(s):
    e_i = [0] * s
    e_i[i] = 1
    cols.append([int(v) for v in vs.syndrome(e_i)])
A_syn = np.array(cols, dtype=np.int64).T % p        # 17 x 32

print(f"\n=== (32,15) planted pencil legs (Theorem P), p = {p} ===")
wf_ok = True
for v in (1, 2, 4):
    Yw_idx = random.sample(range(half), v)
    Yw = [dom_h[i] for i in Yw_idx]
    V = [1]
    for y in Yw:
        V = polymul(p, V, [(-y) % p, 0, 1])
    while True:
        Up = [random.randrange(p) for _ in range(2 * v)]
        if any(Up):
            break
    z17Up = [0] * (r + 1) + Up
    _, negU = polydivmod(p, z17Up, V)
    U = [(-c) % p for c in negU]
    num = [(a + b) % p for a, b in
           zip(U + [0] * (len(z17Up) - len(U)), z17Up)]
    Bq, rem = polydivmod(p, num, V)
    assert all(c == 0 for c in rem), "planting: V must divide"
    Bstar = (Bq + [0] * (r + 1 - len(Bq)))[:r + 1]
    # bp -> b (sign is involutive per entry), then solve for a word
    btarget = [sign ** j * Bstar[j] % p for j in range(r + 1)]
    M = np.concatenate([A_syn % p, np.array(btarget,
                       dtype=np.int64).reshape(-1, 1)], axis=1)
    nrow = M.shape[0]
    rank = 0
    piv_cols = []
    for col in range(s):
        pv = None
        for rr in range(rank, nrow):
            if M[rr, col] % p:
                pv = rr
                break
        if pv is None:
            continue
        M[[rank, pv]] = M[[pv, rank]]
        M[rank] = M[rank] * pow(int(M[rank, col]), p - 2, p) % p
        for rr in range(nrow):
            if rr != rank and M[rr, col] % p:
                M[rr] = (M[rr] - M[rr, col] * M[rank]) % p
        piv_cols.append(col)
        rank += 1
        if rank == nrow:
            break
    wsol = [0] * s
    for rr, col in enumerate(piv_cols):
        wsol[col] = int(M[rr, s])
    bp_check = syndrome(p, s, k, wsol)
    check(f"plant v={v}: word realizes the planted syndrome",
          bp_check == [c % p for c in Bstar])
    okP = True
    for ell in range(5):
        h = r - 2 * ell
        joints = {Yc for Yc in combinations(range(half), ell)
                  if joint_direct(p, bp_check,
                                  [dom_h[i] for i in Yc], h)}
        expect = ({Yc for Yc in combinations(range(half), ell)
                   if set(Yw_idx) <= set(Yc)} if ell >= v else set())
        okP &= joints == expect
    check(f"plant v={v}: joint sets at l <= 4 are EXACTLY the "
          f"pencil over Y_W (J_l = C(16-{v}, l-{v}))", okP)

# the unconditional word-free curve
Nl = {ell: comb(half, ell) * comb(half - ell, r - 2 * ell)
      for ell in range(r // 2)}
config = sum(2 ** (r - 2 * ell - 1) * Nl[ell] for ell in range(r // 2))
jlow = sum(2 ** (r - 2 * ell - 1) * comb(half - 1, ell - 1)
           * comb(half - ell, r - 2 * ell) for ell in range(1, 5))
jmid = sum(2 ** (r - 2 * ell - 1) * comb(half, ell)
           * comb(half - ell, r - 2 * ell) for ell in range(5, 8))
WF = config + jlow + jmid + 810
print(f"\n  WORD-FREE cut bound: config {config:,} + pencil-J(l<=4) "
      f"{jlow:,} + trivial-J(5..7) {jmid:,} + B_mult top 810 = {WF:,}"
      f"  (trivial C(32,16) = {comb(32, 16):,})")
print("        t | word-free shower | trivial | ratio | extremal-ref")
beats = 0
for t in range(17, 22):
    sh = WF / comb(t, r)
    tr = comb(32, 16) / comb(t, r)
    print(f"       {t:2d} | {sh:16,.0f} | {tr:11,.0f} | {tr / sh:5.2f} | "
          f"{REF_EXTREMAL[t]:11,}")
    beats += sh < tr
check(f"WORD-FREE curve beats trivial ownership at {beats}/5 band points "
      f"(issue #61 acceptance)", beats == 5)

print(f"\n{'ALL PASS' if all(checks) else 'FAILURES'} "
      f"({len(checks)} checks, {time.time() - t0:.0f}s)")
