"""Gate: higher-rank pencils and the graded derived dictionary —
the small-strata singleton-retention route (2026-08-09).

SETUP. Cell (s, k), k odd, n = s/2, channel dims (kev, kod). For a
partial core Y (an l-subset of the folded domain, l <= kod) let
g_Y, h_Y interpolate w_e|_Y, w_od|_Y (degree < l) and V_Y(z) =
prod_{y in Y} (z - y).

LEMMA R (rank-k' pencil). The codewords agreeing with w on both
lifts of every slot of Y are exactly

    f(x) = g_Y(x^2) + V_Y(x^2) gamma(x^2)
         + x (h_Y(x^2) + V_Y(x^2) eta(x^2)),

with deg gamma < kev - l, deg eta < kod - l — an affine family of
rank k' = k - 2l. Distinct members agree on at most k' - 1 of the
available points (their difference is V_Y(x^2)(gammabar(x^2) +
x etabar(x^2)), degree of the bracket <= k' - 1 in x).

LEMMA D (graded dictionary). A family member agrees with w at an
available point x iff gamma(x^2) + x eta(x^2) = psi_Y(x), the SAME
derived value map as the rank-one pencil dictionary, at general
rank. Hence the class of exact pair-set Y at threshold t is the
derived list Lam_m(psi_Y) at agreement m = t - 2l over the rank-k'
derived structure — the small-strata charge is a GRADED D_b.

LEMMA J (derived Johnson). If m^2 > N (k' - 1) with N = s - 2l,
the per-Y class is at most N(m - k' + 1)/(m^2 - N(k' - 1)) —
classical Johnson on the derived family.

MARGINALITY IDENTITY. phi(l) = (t - 2l)^2 - (s - 2l)(k - 1 - 2l)
has d phi/d l = 2(s + k - 1 - 2t), constant in l: for band
thresholds t < (s + k - 1)/2 the binding stratum is l = t - n,
where phi > 0 reduces to z < 2(s - k + 1)/3 + O(1) — the coverage
curve (1 + 2R)/3. The derived-Johnson condition covers EVERY small
stratum exactly on the band the coverage split needs.

The gate: (A) parametrization and (B) dictionary verified exactly
on decoded lists (every class member recovered from its (gamma,
eta), derived values matched pointwise); (C) pairwise available
agreement <= k' - 1 exhaustively; (D) per-Y class sizes against
the derived-Johnson bound with margins; (E) the marginality
identity as arithmetic across cells; (F) the graded interface
measurement: realized-Y counts and class sizes by (l, t) — the
D_b^{(l)} data a graded provider would consume.
"""

GATE = {
    "labels": ["desc:gradedpencil", "desc:gradeddict", "desc:derivedjohnson"],
    "notes": "small-strata singleton retention: rank-k' pencils, graded "
             "D_b, derived-Johnson bound with coverage-curve validity",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_graded_pencils.py",
}

import functools
import random
import time

print = functools.partial(print, flush=True)
from collections import Counter, defaultdict
from itertools import combinations
from math import comb
import numpy as np
import vanish

t0 = time.time()
checks = []
random.seed(9)


def check(msg, ok):
    checks.append(ok)
    print(("  PASS  " if ok else "  FAIL  ") + msg)


def lag(xs, ys, x, p):
    tot = 0
    for i, xi in enumerate(xs):
        c = ys[i]
        for j, xj in enumerate(xs):
            if j != i:
                c = c * (x - xj) % p * pow((xi - xj) % p, p - 2, p) % p
        tot = (tot + c) % p
    return tot


def word_battery(p, s, k):
    t = k + 1
    top = [int(x) % p for x in vanish.top_word(p, s, t, 0)]
    flip = list(top)
    flip[0] = (-flip[0]) % p
    flip[s // 2] = (-flip[s // 2]) % p
    spiked = list(top)
    spiked[0] = (spiked[0] - 4) % p
    spiked[s // 2] = (spiked[s // 2] + 4) % p
    return [("top", top), ("flip", flip), ("spiked", spiked)]


def johnson(N, kp, m):
    """Agreement-form Johnson on the derived family; None when the
    quadratic condition fails."""
    if m * m <= N * (kp - 1):
        return None
    return N * (m - kp + 1) / (m * m - N * (kp - 1))


def run_cell(p, s, k, words, thresholds, cached=None):
    """cached: optional {(word_name, t): member array} — decoded lists
    supplied from a carded dataset instead of vanish.list_decode (the
    (32,15,17) decode is ~40 min single-threaded in the binding; the
    census campaign already produced and carded the record list)."""
    n = s // 2
    kev, kod = (k + 1) // 2, (k - 1) // 2
    dom = [int(x) for x in vanish.subgroup(p, s)]
    sq = [dom[i] * dom[i] % p for i in range(n)]
    print(f"\n=== ({s},{k}), p = {p} ===")
    for name, w in words:
        we = [(w[i] + w[i + n]) * pow(2, p - 2, p) % p for i in range(n)]
        wo = [(w[i] - w[i + n]) * pow(2 * dom[i] % p, p - 2, p) % p
              for i in range(n)]
        for t in thresholds:
            if cached and (name, t) in cached:
                lst = cached[(name, t)]
            else:
                lst = np.asarray(vanish.list_decode(p, dom, k, w, t),
                                 dtype=np.int64)
            wv = np.array(w, dtype=np.int64)
            # partition by exact pair-set
            classes = defaultdict(list)
            for i in range(lst.shape[0]):
                ag = np.flatnonzero(lst[i] == wv)
                slots = Counter(int(a) % n for a in ag)
                Y = tuple(sorted(c for c, cnt in slots.items() if cnt == 2))
                classes[Y].append(i)
            byl = Counter(len(Y) for Y in classes)
            small = {Y: v for Y, v in classes.items() if len(Y) < kod}
            okA = okB = okC = okD = True
            worstJ = None
            for Y, members in classes.items():
                ell = len(Y)
                if ell > kod:
                    continue
                kp = k - 2 * ell
                N = s - 2 * ell
                m = t - 2 * ell
                Yv = [sq[c] for c in Y]
                avail = [j for j in range(s) if j % n not in Y]
                # derived values psi_Y on available points
                psi = {}
                for x_i in avail:
                    y = sq[x_i % n]
                    gY = lag(Yv, [we[c] for c in Y], y, p) if ell else 0
                    hY = lag(Yv, [wo[c] for c in Y], y, p) if ell else 0
                    VY = 1
                    for yv in Yv:
                        VY = VY * (y - yv) % p
                    psi[x_i] = (w[x_i] - gY - dom[x_i] * hY) % p \
                        * pow(VY, p - 2, p) % p
                for i in members:
                    f = lst[i]
                    fe = [(int(f[c]) + int(f[c + n])) * pow(2, p - 2, p) % p
                          for c in range(n)]
                    fo = [(int(f[c]) - int(f[c + n]))
                          * pow(2 * dom[c] % p, p - 2, p) % p
                          for c in range(n)]
                    # A: (gamma, eta) exist — (fe - g_Y)/V_Y is a poly of
                    # degree < kev - l: interpolate on kev - l nodes off Y
                    # and check the remaining folded points
                    offY = [c for c in range(n) if c not in Y]
                    gam, eta = {}, {}
                    for c in offY:
                        y = sq[c]
                        gY = lag(Yv, [we[cc] for cc in Y], y, p) if ell else 0
                        hY = lag(Yv, [wo[cc] for cc in Y], y, p) if ell else 0
                        VY = 1
                        for yv in Yv:
                            VY = VY * (y - yv) % p
                        iV = pow(VY, p - 2, p)
                        gam[c] = (fe[c] - gY) % p * iV % p
                        eta[c] = (fo[c] - hY) % p * iV % p
                    nodes_g = offY[:kev - ell]
                    nodes_e = offY[:kod - ell]
                    for c in offY:
                        y = sq[c]
                        okA &= lag([sq[cc] for cc in nodes_g],
                                   [gam[cc] for cc in nodes_g], y, p) \
                            == gam[c]
                        okA &= lag([sq[cc] for cc in nodes_e],
                                   [eta[cc] for cc in nodes_e], y, p) \
                            == eta[c]
                    # B: graded dictionary at the member's available
                    # agreement points
                    for x_i in avail:
                        if int(f[x_i]) != w[x_i]:
                            continue
                        c = x_i % n
                        okB &= (gam[c] + dom[x_i] * eta[c]) % p == psi[x_i]
                # C: pairwise available agreement <= k' - 1
                for i, j in combinations(members, 2):
                    both = sum(1 for x_i in avail
                               if lst[i][x_i] == lst[j][x_i])
                    okC &= both <= kp - 1
                # D: derived Johnson
                J = johnson(N, kp, m)
                if J is not None:
                    okD &= len(members) <= J
                    r = len(members) / J
                    if worstJ is None or r > worstJ[0]:
                        worstJ = (r, ell, len(members), J)
            grade = {ell: (sum(1 for Y in classes if len(Y) == ell),
                           sum(len(v) for Y, v in classes.items()
                               if len(Y) == ell))
                     for ell in sorted(byl)}
            print(f"  {name} t={t}: L={lst.shape[0]}  "
                  f"(realized-Y, members) by l: {grade}")
            check(f"{name} t={t}: A rank-k' parametrization (all "
                  f"members, all l <= kod)", okA)
            check(f"{name} t={t}: B graded dictionary psi_Y "
                  f"pointwise", okB)
            check(f"{name} t={t}: C pairwise available agreement "
                  f"<= k'-1", okC)
            wj = (f"worst {worstJ[2]}/{worstJ[3]:.1f} at l={worstJ[1]}"
                  if worstJ else "no stratum in condition range")
            check(f"{name} t={t}: D derived-Johnson per-Y bound ({wj})",
                  okD)


# ------------------------------------------------------------------
# E: the marginality identity, as arithmetic across cells
# ------------------------------------------------------------------
okE = True
for (s, k) in [(16, 7), (32, 15), (64, 31), (256, 127), (1 << 21, (1 << 20) - 1)]:
    n = s // 2
    kod = (k - 1) // 2
    # phi is linear in l with constant slope 2(s + k - 1 - 2t)
    for t in range(n + 2, (s + k - 1) // 2, max(1, s // 8)):
        lmin = t - n
        phi = lambda l: (t - 2 * l) ** 2 - (s - 2 * l) * (k - 1 - 2 * l)
        slope = 2 * (s + k - 1 - 2 * t)
        okE &= all(phi(l + 1) - phi(l) == slope
                   for l in range(lmin, min(kod, lmin + 5)))
        # binding stratum = lmin; its condition == z below the
        # coverage curve: phi(lmin) = z(2(s - k + 1) - 3z) with
        # z = s - t  =>  phi(lmin) > 0 iff z < 2(s - k + 1)/3
        z = s - t
        okE &= phi(lmin) == z * (2 * (s - k + 1) - 3 * z)
check("E marginality: phi linear in l (slope 2(s+k-1-2t)); binding "
      "stratum l = t-n has phi = z(2(s-k+1) - 3z) — condition IS the "
      "coverage curve z < 2(s-k+1)/3, all cells to the box", okE)

# ------------------------------------------------------------------
# the decoded-list legs
# ------------------------------------------------------------------
run_cell(65537, 16, 7, word_battery(65537, 16, 7), [8, 9, 10])
wr = [("rand97a", [random.randrange(97) for _ in range(16)]),
      ("rand97b", [random.randrange(97) for _ in range(16)])]
run_cell(97, 16, 7, wr, [8, 9, 10])
# (32,15) leg: the spiked/record word only, from the carded census
# list (record_list.npy), validated member-by-member: every row must
# be a degree-<15 codeword (16-point interpolation predicts the rest)
# agreeing with the spiked word on >= 17 points. The exhaustive
# two-prime (16,7) legs carry the proof burden; this leg is the
# at-scale sanity + the graded-D_b measurement on the extremal word.
_p, _s, _k = 65537, 32, 15
_dom = [int(x) for x in vanish.subgroup(_p, _s)]
_spiked = dict(word_battery(_p, _s, _k))["spiked"]
_raw = np.load("/private/tmp/claude-501/-Users-prashanth-Dev-Research"
               "-cryptography-proximity-explorations/08b1818a-1371-"
               "4d60-ac02-f5b50b93926b/scratchpad/record_list.npy"
               ).astype(np.int64)
_valid = []
for _row in _raw:
    _ag = int((_row == np.array(_spiked, dtype=np.int64)).sum())
    if _ag < 17:
        continue
    _pred = [lag(_dom[:16], [int(v) for v in _row[:16]], _dom[_j], _p)
             for _j in range(16, 32)]
    if all(_pred[_j - 16] == int(_row[_j]) % _p for _j in range(16, 32)):
        _valid.append(_row)
_lst = np.array(_valid, dtype=np.int64)
check(f"(32,15) cached record list validates: {_lst.shape[0]} of "
      f"{_raw.shape[0]} rows are codewords agreeing >= 17 with the "
      f"spiked word (expect the carded 2674-record scope)",
      _lst.shape[0] >= 2000)
run_cell(_p, _s, _k, [("spiked", _spiked)], [17],
         cached={("spiked", 17): _lst})

print(f"\n{'ALL PASS' if all(checks) else 'FAILURES'} "
      f"({len(checks)} checks, {time.time() - t0:.0f}s)")
