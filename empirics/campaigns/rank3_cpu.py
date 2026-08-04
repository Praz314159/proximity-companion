"""Arm A of the rank-3 falsification campaign: the CPU sweep at (16,7,9).

Tail rigidity as stated says heavy words have impulse rank at most 2.
This driver sweeps the four mixed corners of the rank-3 syndrome
stratum at the base cell (spec: RANK3-FALSIFICATION.md) and measures,
per stratum, the best list size at t = 9 against the cell's rank-2
tier L = 18 (the sign-flip word). Position grids are exhaustive; weight
coordinates run over declared lattices plus random off-lattice draws.
The output payload records exactly what was covered.

Method: screen then confirm. The (k+1)-level cut bounds the list by
the disjointness ("shower") inequality L_9 <= |Z(b)| / C(9, 8):
agreement 9-sets of distinct codewords meet in at most k - 1 = 6 < 8
points, so their 8-subsets land disjointly in the cut. Candidates are
screened by batched cut counts (Rust kernel), then decoded exactly in
descending cut order until the bound rules out both a new maximum and
a tier hit. Every reported L is an exact decode; the screen only
prunes.

Gates before any measurement: the pinned sign-flip decode L = 18, the
top-word zero at t = 9, the pinned cuts 810/461, the
syndrome/word_from_syndrome roundtrip, syndrome linearity, and a
shower-bound spot check on random words.

Usage:
  python rank3_cpu.py --smoke          # end-to-end pipeline check
  python rank3_cpu.py --out DIR        # the full arm-A sweep
"""
import argparse
import json
import math
import os
import time
from itertools import combinations

import numpy as np
import vanish

P, S, K, R, T = 65537, 16, 7, 8, 9
TIER = 18
SHOWER = math.comb(T, R)  # 9


class Cell:
    """The (16,7,9) instruments: domain, delta syndromes, base words."""

    def __init__(self):
        self.dom = list(vanish.subgroup(P, S))
        self.vs = vanish.VsSpace(P, S, K)
        self.zeta = self.dom[1]
        assert pow(self.zeta, 8, P) == P - 1, "dom not in power order"
        assert self.dom[8] == P - 1, "antipodal offset convention"
        # syndromes of the value deltas, one per domain index
        self.dsyn = np.array(
            [self.vs.syndrome([1 if i == j else 0 for i in range(S)])
             for j in range(S)], dtype=np.int64)
        # the classified base: top words, one per mu_16 class
        self.top = [list(map(int, vanish.top_word(P, S, R, c)))
                    for c in range(S)]
        self.bsyn = np.array([self.vs.syndrome(w) for w in self.top],
                             dtype=np.int64)
        # the sign-flip extremizer (the rank-2 tier holder)
        flip = [(pow(x, 7, P) + pow(x, 15, P)) % P for x in self.dom]
        flip[0] = (flip[0] - 4) % P
        flip[8] = (flip[8] + 4) % P
        self.flip = flip

    def lattice(self, mmax):
        """The weight lattice mu_16 * {1..mmax}, duplicate-free."""
        return [(pow(self.zeta, a, P) * m) % P
                for a in range(S) for m in range(1, mmax + 1)]

    def decode_L(self, b):
        w = vanish.word_from_syndrome(P, self.dom, R, [int(x) for x in b])
        return int(vanish.list_decode(P, self.dom, K,
                                      [int(x) for x in w], T).shape[0])


def gates(cell):
    l_flip = vanish.list_decode(P, cell.dom, K, cell.flip, T).shape[0]
    assert l_flip == TIER, f"gate: sign-flip L = {l_flip} != {TIER}"
    top12 = cell.top[12]
    l_top = vanish.list_decode(P, cell.dom, K, top12, T).shape[0]
    assert l_top == 0, f"gate: top word L(t=9) = {l_top} != 0"
    cut_top = int(vanish.cut_counts(P, cell.dom, R,
                                    [list(map(int, cell.bsyn[12]))])[0])
    cut_flip = int(vanish.cut_counts(
        P, cell.dom, R, [list(map(int, cell.vs.syndrome(cell.flip)))])[0])
    assert (cut_top, cut_flip) == (810, 461), \
        f"gate: pinned cuts {(cut_top, cut_flip)} != (810, 461)"
    # roundtrip: a sparse syndrome realizes as a word with that syndrome
    b = [0] * (S - R + 1)
    b[2], b[6] = 5, 123
    w = vanish.word_from_syndrome(P, cell.dom, R, b)
    assert list(map(int, cell.vs.syndrome(list(map(int, w))))) == b, \
        "gate: syndrome roundtrip"
    # linearity of the syndrome map
    rng = np.random.default_rng(2)
    w1, w2 = (rng.integers(0, P, S) for _ in range(2))
    s1 = np.array(cell.vs.syndrome([int(x) for x in w1]), dtype=np.int64)
    s2 = np.array(cell.vs.syndrome([int(x) for x in w2]), dtype=np.int64)
    s12 = np.array(cell.vs.syndrome(
        [int(x) for x in (w1 + 3 * w2) % P]), dtype=np.int64)
    assert ((s1 + 3 * s2 - s12) % P == 0).all(), "gate: syndrome linearity"
    # the shower bound holds on random words
    ws = [[int(x) for x in rng.integers(0, P, S)] for _ in range(100)]
    bs = [list(map(int, cell.vs.syndrome(w))) for w in ws]
    cuts = vanish.cut_counts(P, cell.dom, R, bs)
    for w, c in zip(ws, cuts):
        lw = vanish.list_decode(P, cell.dom, K, w, T).shape[0]
        assert lw <= int(c) / SHOWER, f"gate: shower violated ({lw}, {c})"
    print("gates: PASS (flip 18, top 0, cuts 810/461, roundtrip, "
          "linearity, shower x100)")


# ---------------------------------------------------------------------------
# Strata: each pool maps a flat index to a syndrome; chunks assemble in
# numpy. Decode reconstructs the word from the syndrome alone (words
# with equal syndromes differ by a codeword, so their lists translate).

class Pool:
    name = ""
    coverage = ""

    def __len__(self):
        raise NotImplementedError

    def syndromes(self, lo, hi):
        raise NotImplementedError

    def params(self, idx):
        raise NotImplementedError


class ThreeSpikes(Pool):
    """S1: three syndrome spikes. Positions exhaustive over C(9,3)
    triples; l1 over {1..mmax1} (mu_16-scaling removes the first
    weight's phase), l2 and l3 over the full lattice."""

    def __init__(self, cell, mmax1=8, mmax=8):
        self.name = "S1-three-spikes"
        self.pos = list(combinations(range(S - R + 1), 3))
        self.w1 = list(range(1, mmax1 + 1))
        self.lam = cell.lattice(mmax)
        self.coverage = (f"positions C(9,3)={len(self.pos)} exhaustive; "
                         f"l1 in 1..{mmax1}, l2,l3 in mu16*{{1..{mmax}}}")
        self.shape = (len(self.pos), len(self.w1),
                      len(self.lam), len(self.lam))

    def __len__(self):
        return int(np.prod(self.shape))

    def _split(self, idx):
        i, rem = np.divmod(idx, self.shape[1] * self.shape[2] * self.shape[3])
        a, rem = np.divmod(rem, self.shape[2] * self.shape[3])
        b, c = np.divmod(rem, self.shape[3])
        return i, a, b, c

    def syndromes(self, lo, hi):
        idx = np.arange(lo, hi, dtype=np.int64)
        i, a, b, c = self._split(idx)
        pos = np.array(self.pos, dtype=np.int64)[i]
        out = np.zeros((len(idx), S - R + 1), dtype=np.int64)
        rows = np.arange(len(idx))
        out[rows, pos[:, 0]] = np.array(self.w1)[a]
        out[rows, pos[:, 1]] = np.array(self.lam)[b]
        out[rows, pos[:, 2]] = np.array(self.lam)[c]
        return out

    def params(self, idx):
        i, a, b, c = self._split(np.array([idx]))
        return {"positions": list(self.pos[int(i[0])]),
                "weights": [self.w1[int(a[0])], self.lam[int(b[0])],
                            self.lam[int(c[0])]]}


class BasePlusDeltas(Pool):
    """Shared shape for S2/S3/S4 and the seeded pool: a base syndrome
    plus weighted value deltas at chosen domain indices."""

    def __init__(self, name, coverage, cell, bases, base_names, sites,
                 lams):
        # sites: list of index-tuples; lams: one weight list per site slot
        self.name, self.coverage = name, coverage
        self.cell = cell
        self.bases = np.array(bases, dtype=np.int64)
        self.base_names = base_names
        self.sites = np.array(sites, dtype=np.int64)
        self.lams = [np.array(l, dtype=np.int64) for l in lams]
        self.shape = (len(bases), len(sites),
                      *(len(l) for l in self.lams))

    def __len__(self):
        return int(np.prod(self.shape))

    def _split(self, idx):
        out = []
        rem = idx
        for d in range(len(self.shape) - 1):
            tail = int(np.prod(self.shape[d + 1:]))
            q, rem = np.divmod(rem, tail)
            out.append(q)
        out.append(rem)
        return out

    def syndromes(self, lo, hi):
        idx = np.arange(lo, hi, dtype=np.int64)
        parts = self._split(idx)
        b = self.bases[parts[0]].copy()
        site = self.sites[parts[1]]
        for slot in range(site.shape[1]):
            w = self.lams[slot][parts[2 + slot]]
            b = (b + w[:, None] * self.cell.dsyn[site[:, slot]]) % P
        return b

    def params(self, idx):
        parts = self._split(np.array([idx]))
        site = self.sites[int(parts[1][0])]
        return {"base": self.base_names[int(parts[0][0])],
                "delta_sites": [int(x) for x in site],
                "delta_weights": [int(self.lams[s][int(parts[2 + s][0])])
                                  for s in range(len(site))]}


class RandomPool(Pool):
    """Off-lattice control: the stratum's shape with uniform weights."""

    def __init__(self, name, cell, template, n, seed):
        self.name = name
        self.coverage = f"{n} uniform-weight draws of the {template.name} shape"
        self.cell, self.template, self.n = cell, template, n
        self.rng = np.random.default_rng(seed)
        # pre-draw shape indices and weights so index -> params is stable
        tshape = template.shape
        self.pick = [self.rng.integers(0, tshape[d], n)
                     for d in range(2 if isinstance(template, BasePlusDeltas)
                                    else 1)]
        nw = (len(template.lams) if isinstance(template, BasePlusDeltas)
              else 3)
        self.weights = self.rng.integers(1, P, (n, nw))

    def __len__(self):
        return self.n

    def syndromes(self, lo, hi):
        t = self.template
        out = np.zeros((hi - lo, S - R + 1), dtype=np.int64)
        if isinstance(t, BasePlusDeltas):
            b = t.bases[self.pick[0][lo:hi]].copy()
            site = t.sites[self.pick[1][lo:hi]]
            for slot in range(site.shape[1]):
                w = self.weights[lo:hi, slot]
                b = (b + w[:, None] * self.cell.dsyn[site[:, slot]]) % P
            return b
        pos = np.array(t.pos, dtype=np.int64)[self.pick[0][lo:hi]]
        rows = np.arange(hi - lo)
        for slot in range(3):
            out[rows, pos[:, slot]] = self.weights[lo:hi, slot]
        return out

    def params(self, idx):
        t = self.template
        if isinstance(t, BasePlusDeltas):
            site = t.sites[int(self.pick[1][idx])]
            return {"base": t.base_names[int(self.pick[0][idx])],
                    "delta_sites": [int(x) for x in site],
                    "delta_weights": [int(x) for x in self.weights[idx]]}
        return {"positions": list(t.pos[int(self.pick[0][idx])]),
                "weights": [int(x) for x in self.weights[idx]]}


def build_pools(cell, smoke=False):
    m1, m8, m4, nrand = (2, 1, 1, 500) if smoke else (8, 8, 4, 200_000)
    lam8, lam4 = cell.lattice(m8), cell.lattice(m4)
    nonanti = [(i, j) for i, j in combinations(range(S), 2) if j != i + 8]
    if smoke:
        nonanti = nonanti[:8]
    anti = [(i, i + 8) for i in range(S // 2)]
    singles = [(i,) for i in range(S)]
    base_names = [f"top(c={c})" for c in range(S)]
    s1 = ThreeSpikes(cell, mmax1=m1, mmax=m8)
    s2 = BasePlusDeltas(
        "S2-top+nonantipodal-pair",
        f"16 top classes x {len(nonanti)} non-antipodal pairs x "
        f"(mu16*{{1..{m4}}})^2",
        cell, cell.bsyn, base_names, nonanti, [lam4, lam4])
    s3 = BasePlusDeltas(
        "S3-top+single-delta",
        f"16 top classes x 16 sites x mu16*{{1..{m8}}}",
        cell, cell.bsyn, base_names, singles, [lam8])
    # S4: base degraded to one syndrome spike (position x weight), plus
    # a general-weight antipodal pair
    spike_bases, spike_names = [], []
    for j in range(S - R + 1):
        for l in range(1, m1 + 1):
            b = np.zeros(S - R + 1, dtype=np.int64)
            b[j] = l
            spike_bases.append(b)
            spike_names.append(f"spike(j={j},l={l})")
    s4 = BasePlusDeltas(
        "S4-spike+antipodal-pair",
        f"{len(spike_bases)} spike bases (j in 0..8, l in 1..{m1}) x "
        f"8 antipodal pairs x (mu16*{{1..{m4}}})^2",
        cell, spike_bases, spike_names, anti, [lam4, lam4])
    flip_syn = np.array([cell.vs.syndrome(cell.flip)], dtype=np.int64)
    sf = BasePlusDeltas(
        "Sf-signflip+third-delta",
        f"sign-flip word x 16 sites x mu16*{{1..{m8}}}",
        cell, flip_syn, ["sign-flip"], singles, [lam8])
    pools = [s1, s2, s3, s4, sf]
    pools += [RandomPool(f"{t.name}-random", cell, t, nrand, seed=100 + i)
              for i, t in enumerate((s1, s2, s4))]
    return pools


# ---------------------------------------------------------------------------

def classify(cell, b):
    """Family membership of a syndrome: the rank-2 classified family
    can reappear inside the general-weight strata (the smoke run's S4
    tier hits reconstructed the sign-flip word), so every hit is
    labeled. "two-spike" covers the two-monomial class; "top(c)+pair(i)"
    covers the spiked composition with arbitrary pair weights; anything
    else is a genuine rank-3 discovery."""
    bv = [int(x) % P for x in b]
    if sum(1 for x in bv if x) <= 2:
        return "two-spike"
    for c in range(S):
        base = [int(x) for x in cell.bsyn[c]]
        for i in range(S // 2):
            span = [base, [int(x) for x in cell.dsyn[i]],
                    [int(x) for x in cell.dsyn[i + 8]]]
            red = vanish.reduce_mod_span([bv], span, P)
            if all(int(x) % P == 0 for x in red[0]):
                return f"top(c={c})+pair(i={i})"
    return "novel"


def screen(cell, pool, chunk=1 << 16, log=print):
    cuts = np.zeros(len(pool), dtype=np.int32)
    t0 = time.time()
    for lo in range(0, len(pool), chunk):
        hi = min(lo + chunk, len(pool))
        bs = pool.syndromes(lo, hi).tolist()
        cuts[lo:hi] = np.asarray(vanish.cut_counts(P, cell.dom, R, bs),
                                 dtype=np.int32)
        if lo // chunk % 32 == 0:
            done = hi / len(pool)
            log(f"    screen {100 * done:5.1f}%  "
                f"({time.time() - t0:.0f}s)", flush=True)
    return cuts


def _init_worker():
    global _WCELL
    _WCELL = Cell()


def _decode_batch(bs):
    return [_WCELL.decode_L(b) for b in bs]


class Workers:
    """A process pool of decode workers, each owning its own Cell."""

    def __init__(self, nprocs):
        import multiprocessing as mp
        self.pool_size = nprocs
        self.pool = mp.get_context("spawn").Pool(
            nprocs, initializer=_init_worker)

    def decode(self, bs):
        k = math.ceil(len(bs) / self.pool_size)
        chunks = [bs[i:i + k] for i in range(0, len(bs), k)]
        return [l for out in self.pool.map(_decode_batch, chunks)
                for l in out]


def confirm(cell, pool, cuts, workers=None, log=print):
    """Exact decodes in descending cut order, batched across a process
    pool. The stop rule: a candidate whose shower bound does not exceed
    the running maximum can only tie it, so decoding continues exactly
    while the bound beats the maximum or still reaches the tier."""
    order = np.argsort(cuts, kind="stable")[::-1]
    n = len(order)
    best_l, best_idx, decoded, hits = 0, None, 0, []
    t0 = time.time()
    batch = (workers.pool_size if workers else 1) * 32
    pos = 0
    while pos < n:
        take = []
        for pos in range(pos, n + 1):
            if pos == n or len(take) >= batch:
                break
            i = int(order[pos])
            bound = cuts[i] / SHOWER
            if cuts[i] < SHOWER:  # bound < 1: the list is empty
                pos = n
                break
            if decoded and not (bound > best_l or bound >= TIER):
                pos = n
                break
            take.append(i)
        if not take:
            break
        bs = [pool.syndromes(i, i + 1)[0] for i in take]
        if workers:
            ls = workers.decode(bs)
        else:
            ls = [cell.decode_L(b) for b in bs]
        decoded += len(take)
        for i, b, l in zip(take, bs, ls):
            if l > best_l:
                best_l, best_idx = l, i
            if l >= TIER:
                hits.append({"index": i, "L": l, "cut": int(cuts[i]),
                             "family": classify(cell, b),
                             **pool.params(i)})
        if decoded // batch % 10 == 0:
            log(f"    confirm: {decoded} decodes, best {best_l} "
                f"({time.time() - t0:.0f}s)", flush=True)
    best = None
    if best_idx is not None:
        best = {**pool.params(best_idx),
                "family": classify(
                    cell, pool.syndromes(best_idx, best_idx + 1)[0])}
    return {
        "pool": pool.name, "coverage": pool.coverage,
        "candidates": len(pool), "max_cut": int(cuts.max(initial=0)),
        "decoded": decoded, "best_L": best_l, "best": best,
        "gap_vs_tier": TIER - best_l, "tier_hits": hits,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(__file__), "..", "..", "data",
        "rank3-falsification"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()

    cell = Cell()
    gates(cell)
    workers = Workers(a.procs) if a.procs > 1 else None
    pools = build_pools(cell, smoke=a.smoke)
    results = []
    for pool in pools:
        print(f"  {pool.name}: {len(pool):,} candidates "
              f"[{pool.coverage}]", flush=True)
        cuts = screen(cell, pool)
        res = confirm(cell, pool, cuts, workers=workers)
        print(f"    -> best L = {res['best_L']} (tier {TIER}, gap "
              f"{res['gap_vs_tier']}), {res['decoded']} exact decodes, "
              f"max cut {res['max_cut']}, {len(res['tier_hits'])} tier "
              f"hits", flush=True)
        results.append(res)

    os.makedirs(a.out, exist_ok=True)
    payload = {
        "campaign": "rank3-falsification", "arm": "A-cpu",
        "cell": {"p": P, "s": S, "k": K, "t": T, "rank2_tier": TIER},
        "method": "cut screen (shower bound L <= |Z|/9) + exact decode "
                  "in descending cut order to the adaptive stop rule",
        "smoke": a.smoke,
        "results": results,
    }
    fn = os.path.join(a.out, "armA_16_7_9.json")
    json.dump(payload, open(fn, "w"), indent=1)
    print(f"payload written: {fn}")
    novel_over = [h for r in results for h in r["tier_hits"]
                  if h["family"] == "novel" and h["L"] > TIER]
    print("PREDICTION 1 (no rank-3 word above the rank-2 tier): "
          + ("REFUTED" if novel_over else "HOLDS"))
    for r in results:
        fams = {}
        for h in r["tier_hits"]:
            fams[h["family"]] = fams.get(h["family"], 0) + 1
        note = f"  tier hits by family: {fams}" if fams else ""
        print(f"  {r['pool']}: best {r['best_L']} "
              f"({r['best']['family'] if r['best'] else '-'}) / "
              f"tier {TIER}{note}")


if __name__ == "__main__":
    main()
