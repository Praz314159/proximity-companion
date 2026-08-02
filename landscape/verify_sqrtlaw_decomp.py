"""Stage 63 — the sqrt law decomposed: the unit-equation count IS
the census maximum (notes sec:induction-draft, 'the decomposition').

Per-class fiber statistics of the value map D -> prod(1-y) on the
rung ensembles, against the null model (ensemble/image):

  LOCALIZATION: the target (s/8)(1+t) sits at the TOP of every
  generic class's fiber distribution — rank 0 at level 16 (it IS
  the max fiber in most classes), rank <= 5 of ~550k at level 32
  (fiber 892 vs max 952: within 6% of the census maximum).
  ENHANCEMENT: 3.6x -> 52x over the null across levels — the sqrt
  law is the growth law of the MAXIMAL FIBER, not of averages:
  N(s) ~ (#classes) x (near-max fiber). Hypothesis J's quantity
  and the census maximum are empirically the same number.
  2-ADIC GRADING: enhancement full on primitive product classes
  (892), reduced at order-4 classes (530), collapsed at class 0
  (N = 8, rank 183,550).
  FAMILY CAVEAT: constants {1:1, 2:1992, 4:32944, 8:26084, 16:16,
  32:0} — c = 4 beats the sign-flip's c = 8 by 1.26x at this
  level; the family sup carries a small extra factor.
"""
import sys as _s, os as _o
_s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..'))
from analysis.toolkit import negamul as _tk_negamul  # noqa: E402
import itertools, math, sys
from collections import Counter
import numpy as np
sys.path.insert(0, "/Users/prashanth/Dev/Research/cryptography/proximity_explorations/experiments")
import vanish

P = 2130706433

def exact_level(half, m, const):
    """Exact char-0 stats at small levels: subsets of mu_{2*half}
    minus {1}, size m; negacyclic arithmetic in Z[zeta_{2half}]."""
    HH = half
    def negamul(u, v):
        out = [0] * HH
        for i, ui in enumerate(u):
            if ui:
                for j, vj in enumerate(v):
                    if vj:
                        k = i + j
                        if k < HH: out[k] += ui * vj
                        else: out[k - HH] -= ui * vj
        return out
    def one_minus(e):
        c = [0] * HH; c[0] = 1
        e %= 2 * HH
        if e < HH: c[e] -= 1
        else: c[e - HH] += 1
        return c
    s2 = 2 * HH
    stats = {}
    for D in itertools.combinations(range(1, s2), m):
        cls = sum(D) % s2
        acc = tuple([1] + [0] * (HH - 1))
        for e in D:
            acc = tuple(negamul(list(acc), one_minus(e)))
        stats.setdefault(cls, Counter())[acc] += 1
    total_N = 0
    rows = []
    for cls in sorted(stats):
        fib = stats[cls]
        ens = sum(fib.values())
        img = len(fib)
        # target const*(1 + zeta^cls)
        tgt = [0] * HH
        tgt[0] = const
        z = [0] * HH
        e = cls % s2
        if e < HH: z[e] += 1
        else: z[e - HH] -= 1
        tgt = tuple(tgt[i] + const * z[i] for i in range(HH))
        n = fib.get(tgt, 0)
        mx = max(fib.values())
        rank = sum(1 for v in fib.values() if v > n)
        total_N += n
        rows.append((cls, ens, img, n, mx, rank))
    return total_N, rows

for s2, m, const in ((8, 4, 2), (16, 8, 4)):
    tot, rows = exact_level(s2 // 2, m, const)
    print(f"level {s2}: N = {tot}")
    for cls, ens, img, n, mx, rank in rows:
        if n:
            print(f"  class {cls:2d}: ens {ens:6d} img {img:5d} "
                  f"avg {ens/img:6.2f}  N_c {n:4d}  max {mx:4d}  "
                  f"rank-of-target {rank}")
print(flush=True)

# ---- level 32 by MITM ----
dom = vanish.subgroup(P, 32)
H1, H2 = list(range(1, 16)), list(range(16, 32))
def half(hexp):
    n = len(hexp)
    q = np.zeros(1 << n, dtype=np.uint64)
    size = np.zeros(1 << n, dtype=np.int8)
    esum = np.zeros(1 << n, dtype=np.int16)
    q[0] = 1
    vals = [(1 - dom[e]) % P for e in hexp]
    for mm in range(1, 1 << n):
        b = mm & -mm; i = b.bit_length() - 1; r = mm ^ b
        q[mm] = (q[r] * np.uint64(vals[i])) % np.uint64(P)
        size[mm] = size[r] + 1
        esum[mm] = (esum[r] + hexp[i]) % 32
    g = {}
    for j in range(n + 1):
        sj = size == j
        for s_ in range(32):
            sel = sj & (esum == s_)
            if sel.any():
                g[(j, s_)] = q[sel]
    return g
g1, g2 = half(H1), half(H2)
pp = np.uint64(P)
FAM = [1, 2, 4, 8, 16, 32]   # family scan constants
famN = Counter()
print("level 32 per-class stats:")
totN = 0
summ = {"ens": 0, "img": 0}
for cls in range(32):
    if cls == 16:  # prod y = -1: target 8(1+(-1)) = 0, impossible
        continue
    chunks = []
    for (j1, s1), a in g1.items():
        b = g2.get((16 - j1, (cls - s1) % 32))
        if b is None: continue
        chunks.append(((a[:, None] * b[None, :]) % pp).ravel())
    vals = np.concatenate(chunks)
    vals.sort()
    edge = np.nonzero(np.diff(vals))[0]
    starts = np.concatenate(([0], edge + 1))
    counts = np.diff(np.concatenate((starts, [len(vals)])))
    uniq = vals[starts]
    ens, img = len(vals), len(uniq)
    def fiber_at(v):
        i = np.searchsorted(uniq, v)
        return int(counts[i]) if i < len(uniq) and uniq[i] == v \
            else 0
    base = (1 + dom[cls]) % P
    n = fiber_at(8 * base % P)
    mx = int(counts.max())
    rank = int((counts > n).sum())
    totN += n
    summ["ens"] += ens; summ["img"] += img
    for c in FAM:
        famN[c] += fiber_at(c * base % P)
    if n:
        print(f"  class {cls:2d}: ens {ens:9,} img {img:9,} "
              f"avg {ens/img:6.2f}  N_c {n:5d}  max {mx:6d}  "
              f"rank {rank}")
print(f"level 32: N total = {totN} (stage-62 pin: 26,084)")
print(f"  aggregate: ensemble {summ['ens']:,} image {summ['img']:,}"
      f" -> null avg fiber {summ['ens']/summ['img']:.2f}")
fam = dict(sorted(famN.items()))
ok = (totN == 26084 and summ['img'] == 16999598
      and fam == {1: 1, 2: 1992, 4: 32944, 8: 26084, 16: 16,
                  32: 0})
print(f"[{'PASS' if ok else 'FAIL'}] level-32 decomposition: "
      f"N = {totN:,}, aggregate image {summ['img']:,}, family "
      f"scan {fam}")
print("ALL PASS" if ok else "1 FAILURES")
sys.exit(0 if ok else 1)
