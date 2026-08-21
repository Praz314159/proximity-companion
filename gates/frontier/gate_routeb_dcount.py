"""Gate: cell measurement of the degenerate-triple count D(w) on the
heavy lists at (16,7) t=9: D = 0 on every populated heavy list.

D(w) = the number of degenerate triples on the list of w: member
triples whose complement cloud vectors E_f = coeffs of
prod(1 + b x) are affinely dependent (c1 E1 + c2 E2 + c3 E3 = 0,
sum c = 0; level-agnostic, mixed agreement sizes padded). By
Theorem T + Lemma F these are exactly the seed x core promotions
realizable on the list.  This gate is a measurement of D at the
cell; no consumer of the value is claimed (the annihilator-proof
route that would have consumed a bound D = o(2L - (s-k-1)) is
withdrawn).  The a priori phi-bound is C(L,2) x kappa (quadratic);
the measured value is zero on every populated heavy list.

Positive control (runs first): the same scan on the top word at
(16,7) t=8 must give L = 809 and D = 9,858, the degenerate-rich rung
pinned by gate_value_spread.py, so a zero count below is the scan
finding nothing, not the scan failing to look.

Baseline tier, cell (16,7) t=9: sign-flip extremizer (L = 18,
deficit 28), inverse-law peak (L = 10), inverse-law at the j=8 real
pair (L = 18), inverse-law j=4 (L = 8): D = 0 and zero coincident
cloud points on all; spike words at non-real pairs and random
controls have L < 3 (heaviness sits where the tier law puts it);
t=10 flip list collapses to L = 2 (deep excess vacuously safe).

Scale tier (RUN_SCALE=1, ~50 cpu-minutes, decode-dominated), cell
(32,15) t=17: the record flip word x^15 + x^31 - 4 d_0 + 4 d_16 at
p = 65537: L = 2,678 (a_f histogram {17: 2596, 18: 82}), 3.6M
member pairs, D(w) = 0 against deficit 5,340.  The generic record
value is L = 2,674 = 2592 + 82 (exact at the large primes of dataset
s32-accident-probe); p = 65537 carries the accident profile +4 of
that dataset, so 2,678 = 2,674 + 4 is the expected count at this
prime, not a counting discrepancy.  The baseline tier does not depend
on the scale tier's value.
"""

GATE = {
    "labels": ["splice:routeb-dcount"],
    "notes": "degenerate-triple count D(w) at (16,7) t=9: D = 0 on "
             "every measured heavy list (sign-flip L=18, inverse-law "
             "peaks); positive control top word t=8 D=9858; scale tier "
             "RUN_SCALE=1 at (32,15) t=17 flip word L=2678 (= 2674 + "
             "the +4 accident at 65537), D=0",
    "status": "FRONTIER",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": ["vanish.subgroup", "vanish.top_word", "vanish.list_decode", "vanish.e_syms"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_routeb_dcount.py",
}

import itertools
import os
from collections import Counter
import numpy as np
import vanish

P = 65537
M = (1 << 61) - 1


inv = np.zeros(P, dtype=np.int64)
inv[1] = 1
for a in range(2, P):
    inv[a] = (-(P // a) * inv[P % a]) % P


def scan(s, k, word, t, label, dom):
    """Returns (L, D, ncoinc); prints the row."""
    lst = np.asarray(vanish.list_decode(P, dom, k,
                                        [int(x) for x in word], t),
                     dtype=np.int64)
    L = lst.shape[0]
    if L < 3:
        print(f"  {label}: L = {L} (<3, no triples)", flush=True)
        return L, 0, 0
    wv = np.array([int(x) % P for x in word], dtype=np.int64)
    comps = [np.flatnonzero(lst[i] != wv).tolist() for i in range(L)]
    af = Counter(s - len(c) for c in comps)
    width = max(len(c) for c in comps) + 1
    pts = np.zeros((L, width), dtype=np.int64)
    domv = np.array([int(x) for x in dom], dtype=np.uint64)
    for size in {len(c) for c in comps}:
        idx = [i for i in range(L) if len(comps[i]) == size]
        rows = domv[np.array([comps[i] for i in idx])]
        es = np.asarray(vanish.e_syms(P, rows), dtype=np.int64)
        pts[np.array(idx)[:, None], np.arange(es.shape[1])] = es
    ncoinc = L - len({tuple(r) for r in pts.tolist()})

    def collinear(a, b, c):
        d1 = (pts[b] - pts[a]) % P
        d2 = (pts[c] - pts[a]) % P
        nz = np.flatnonzero(d1)
        if len(nz) == 0:
            return True
        lam = d2[nz[0]] * inv[d1[nz[0]]] % P
        return bool(np.all((d2 - lam * d1) % P == 0))

    rng = np.random.default_rng(20260808)
    R = rng.integers(1, M, size=width + 1, dtype=np.int64)
    found = []
    for a in range(L - 2):
        tgt = np.arange(a + 1, L)
        d = (pts[tgt] - pts[a]) % P
        n = d.shape[0]
        nzrow = d.any(axis=1)
        lead = (d != 0).argmax(axis=1)
        lv = d[np.arange(n), lead]
        lv[~nzrow] = 1
        dn = d * inv[lv][:, None] % P
        h = (R[0] * lead) % M
        for c in range(width):
            h = (h + R[1 + c] * dn[:, c]) % M
        h[~nzrow] = M + 1
        order = np.argsort(h, kind="stable")
        hs = h[order]
        starts = np.flatnonzero(np.r_[True, hs[1:] != hs[:-1]])
        ends = np.r_[starts[1:], len(hs)]
        for gi in np.flatnonzero((ends - starts) >= 2):
            if hs[starts[gi]] == M + 1:
                continue
            js = [int(tgt[order[u]]) for u in range(starts[gi], ends[gi])]
            for x, y in itertools.combinations(js, 2):
                if np.array_equal(pts[x], pts[y]):
                    continue
                if collinear(a, x, y):
                    found.append((a, x, y))
    deficit = 2 * L - (s - k - 1)
    print(f"  {label}: L = {L} (a_f {dict(sorted(af.items()))}), "
          f"coincident {ncoinc}, D(w) = {len(found)}, deficit {deficit}",
          flush=True)
    return L, len(found), ncoinc


s, k = 16, 7
dom = [int(x) for x in vanish.subgroup(P, s)]

print("positive control, cell (16,7), t = 8 (e = 1):", flush=True)
top = list(map(int, vanish.top_word(P, s, 8, 0)))
L, D, nc = scan(s, k, top, 8, "top word (gate_value_spread pin)", dom)
assert (L, D, nc) == (809, 9858, 0), (L, D, nc)

print("cell (16,7), t = 9 (e = 2):", flush=True)

flip = [(pow(x, 7, P) + pow(x, 15, P)) % P for x in dom]
flip[0] = (flip[0] - 4) % P
flip[8] = (flip[8] + 4) % P
L, D, nc = scan(s, k, flip, 9, "sign-flip extremizer", dom)
assert (L, D, nc) == (18, 0, 0)

w = list(map(int, vanish.top_word(P, s, 8, 0)))
w[0] = (w[0] - 4 * pow(dom[0], P - 2, P)) % P
w[2] = (w[2] - 4 * pow(dom[2], P - 2, P)) % P
L, D, nc = scan(s, k, w, 9, "inverse-law peak", dom)
assert (L, D, nc) == (10, 0, 0)

w = list(map(int, vanish.top_word(P, s, 8, 0)))
w[0] = (w[0] - 4 * pow(dom[0], P - 2, P)) % P
w[8] = (w[8] - 4 * pow(dom[8], P - 2, P)) % P
L, D, nc = scan(s, k, w, 9, "inverse-law j=8 (real pair)", dom)
assert (L, D, nc) == (18, 0, 0)

w = list(map(int, vanish.top_word(P, s, 8, 0)))
w[0] = (w[0] - 4 * pow(dom[0], P - 2, P)) % P
w[4] = (w[4] - 4 * pow(dom[4], P - 2, P)) % P
L, D, nc = scan(s, k, w, 9, "inverse-law j=4", dom)
assert (L, D, nc) == (8, 0, 0)

L, D, nc = scan(s, k, flip, 10, "sign-flip, t=10 (e=3)", dom)
assert L == 2

if os.environ.get("RUN_SCALE") == "1":
    s, k = 32, 15
    dom = [int(x) for x in vanish.subgroup(P, s)]
    print("cell (32,15), t = 17 (e = 2) [scale tier]:", flush=True)
    flip32 = [(pow(x, 15, P) + pow(x, 31, P)) % P for x in dom]
    flip32[0] = (flip32[0] - 4) % P
    flip32[16] = (flip32[16] + 4) % P
    L, D, nc = scan(s, k, flip32, 17, "record flip", dom)
    assert (L, D, nc) == (2678, 0, 0), (L, D, nc)
    print("GATE PASS (baseline + scale): D = 0 on every measured "
          "heavy list, both cells")
else:
    print("scale tier (32,15) not run (set RUN_SCALE=1; ~50 min; "
          "measured: L = 2678, D = 0, deficit 5340)")
    print("GATE PASS (baseline): D = 0 on every measured heavy list "
          "at (16,7)")
