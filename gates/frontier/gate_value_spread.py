"""Gate: the rung's degenerate triples and the value-spread law
(WINDOWED-RECURRENCE round 6.5).

At (16,7) t = 8 (e = 1) the rung is degenerate-RICH: support-level
design rigidity is false. Pins:
  - L = 809 rung members, 29,338 equal-intersection candidates;
  - D(top, t=8) = 9,858 degenerate triples: 9,856 core-6 (sigma=2
    seeds) + 2 core-4 (sigma=4 seeds, both (2,2,2)/even-stratum
    with 4Z-coset cores — the first codeword-realized classified
    seeds);
  - THE VALUE-SPREAD LAW: over all 59,144 (triple, core-point)
    events, no two members share a value — pairwise-equal-gap
    count identically ZERO.

Theorem V (proven, round 6.5): for the core-6 population this is
Bezout saturation — |A_i n A_j| = 6 = k-1 exhausts the agreement
budget of distinct codewords, so members disagree everywhere else,
in particular at core points. Corollary: no sigma = 2 degenerate
triple descends into the t = 9 list of ANY spiked word (descent
needs two members sharing a spike value at a common core point) —
the dominant contamination channel from the degenerate-rich rung
into e >= 2 lists is closed for the whole spiked family.
"""

GATE = {
    "labels": ["splice:value-spread"],
    "notes": "rung degenerate triples + value-spread law at (16,7) t=8: "
             "L=809, D(top)=9858 (9856 core-6 sigma=2 + 2 core-4 sigma=4 "
             "seeds); across 59,144 (triple, core-point) events no two "
             "members share a value",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish.subgroup", "vanish.top_word", "vanish.list_decode", "vanish.e_syms"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_value_spread.py",
}

import itertools
from collections import Counter, defaultdict
import numpy as np
import vanish

P = 65537
s, k, t = 16, 7, 8

dom = [int(x) for x in vanish.subgroup(P, s)]
top = list(map(int, vanish.top_word(P, s, 8, 0)))
lst = np.asarray(vanish.list_decode(P, dom, k, top, t), dtype=np.int64)
L = lst.shape[0]
assert L == 809, L
topv = np.array([int(x) % P for x in top], dtype=np.int64)
comps = [np.flatnonzero(lst[i] != topv).tolist() for i in range(L)]
masks = [sum(1 << i for i in c) for c in comps]
gaps = (lst - topv) % P

inv = np.zeros(P, dtype=np.int64)
inv[1] = 1
for a in range(2, P):
    inv[a] = (-(P // a) * inv[P % a]) % P
domv = np.array([int(x) for x in dom], dtype=np.uint64)
rows = domv[np.array(comps)]
pts = np.asarray(vanish.e_syms(P, rows), dtype=np.int64)

by_im = defaultdict(list)
for i, j in itertools.combinations(range(L), 2):
    by_im[(i, masks[i] & masks[j])].append(j)

ncand = ndeg = nevents = neqpair = 0
deg_hist = Counter()
sig4 = []
for (i, m), js in by_im.items():
    if len(js) < 2:
        continue
    for x, y in itertools.combinations(js, 2):
        if (masks[x] & masks[y]) != m:
            continue
        ncand += 1
        d1 = (pts[x] - pts[i]) % P
        d2 = (pts[y] - pts[i]) % P
        nz = np.flatnonzero(d1)
        lam = d2[nz[0]] * inv[d1[nz[0]]] % P
        if not np.all((d2 - lam * d1) % P == 0):
            continue
        ndeg += 1
        core = [u for u in range(s) if m >> u & 1]
        c = len(core)
        sizes = tuple(sorted(bin(mm).count("1") - c
                             for mm in (masks[i], masks[x], masks[y])))
        deg_hist[(c, sizes)] += 1
        if c == 4:
            res = [sorted(set(cc) - set(core))
                   for cc in (comps[i], comps[x], comps[y])]
            prof = tuple(sorted(
                sum(1 for u in r if (u + 8) % 16 in r) // 2 for r in res))
            sig4.append(prof)
        for u in core:
            nevents += 1
            g = [gaps[z][u] for z in (i, x, y)]
            neqpair += sum(1 for a_, b_ in itertools.combinations(g, 2)
                           if a_ == b_)

print(f"rung: L = {L}, candidates = {ncand}, degenerate = {ndeg}")
print(f"degenerate histogram (core, residual sizes): {dict(deg_hist)}")
print(f"sigma=4 realizations: {len(sig4)}, profiles {sig4}")
print(f"value-spread: {nevents} (triple, core-point) events, "
      f"equal-gap pairs = {neqpair}")

assert ncand == 29338, ncand
assert ndeg == 9858, ndeg
assert deg_hist == {(6, (2, 2, 2)): 9856, (4, (4, 4, 4)): 2}, deg_hist
assert sig4 == [(2, 2, 2), (2, 2, 2)], sig4
assert nevents == 59144 and neqpair == 0, (nevents, neqpair)
print("\nGATE PASS: the rung is degenerate-rich, the realized "
      "sigma=4 seeds are even-stratum, and the value-spread law "
      "holds with zero exceptions")
