"""Arm B of the rank-3 falsification campaign: the GPU pool search at
(32, 15, 17).

The base cell's arm (rank3_cpu.py) is exhaustive; this cell is not
exhaustible (the three-spike lattice alone holds 356M candidates), so
arm B is a seeded pool search with loop-until-dry saturation, per the
spec (RANK3-FALSIFICATION.md, vanish #17). Every round draws a pool
per stratum -- lattice draws, uniform draws, and perturbations of the
current leaders and the known rank-2 extremizers -- and pushes it
through a ladder of rigorous upper bounds, decoding exactly only what
survives:

  1. cut matvec (cloud engine pool fitness, ~ms/candidate):
     L <= |Z(b)| / C(17, 16) -- agreement 17-sets of distinct
     codewords meet in at most k - 1 = 14 < 16 points, so their
     16-subsets are disjoint in the cut;
  2. pooled multiplicity counts (gpu_pool_counts, ~1.4 s/candidate):
     L <= mult / C(17, 15) -- each listed codeword contributes at
     least C(t, k) hit multiplicity;
  3. exact distinct list size (gpu_list_size) for the few that could
     still beat the running maximum or reach the tier.

A stratum is dry after DRY consecutive rounds without a new maximum.
Reported maxima are exact decodes; the ladder only prunes.

Gates before any measurement (the campaign discipline): the s = 16
engine selfcheck lives upstream (cloud_engine.py --selfcheck); here
the pod run gates on the theorem-pinned top-word cut at s = 32 --
the (32, 15) top word has every agreement exactly 16, so its cut is
the GS class size N_1(32, 16) = 18,783,360 on the nose -- and on the
pinned record decode L = 2674 (the sign-flip word).

Usage (pod):
  python rank3_gpu.py --gate            # pins only, then exit
  python rank3_gpu.py --out DIR         # the full arm-B search
  python rank3_gpu.py --rounds 4 --out DIR   # bounded trial run
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/workspace")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "..", "..", "vanish", "gpu"))
import vanish  # noqa: E402
from cloud_engine import CloudEngine, GPU  # noqa: E402

if GPU:  # decode kernels are cupy-only; structure tests run without
    from decode_gpu import gpu_pool_counts, gpu_list_size  # noqa: E402


def exact_L(dom, w):
    """Exact distinct list size; overflow would silently truncate, so
    it is a hard failure."""
    l, overflow = gpu_list_size(P, dom, w, K, T)
    assert not overflow, "gpu_list_size overflow — raise cap"
    return int(l)

P = 2_130_706_433  # KoalaBear (field::named)
S, K, R, T = 32, 15, 16, 17
TIER = 2674
SHOWER = math.comb(T, R)      # 17
MULT_FLOOR = math.comb(T, K)  # 136
DRY = 3


class Cell:
    def __init__(self):
        self.dom = list(vanish.subgroup(P, S))
        self.eng = CloudEngine(P, S, K, light=True)
        self.eng.verify_pins(n=8)
        self.cols = self.eng.cols
        assert self.cols == S - R + 1 == 17
        self.zeta = self.dom[1]
        assert self.dom[16] == P - 1, "antipodal offset convention"
        # value-delta syndromes and the classified bases
        vsyn = []
        for j in range(S):
            w = [1 if i == j else 0 for i in range(S)]
            vsyn.append(self._syndrome(w))
        self.dsyn = np.array(vsyn, dtype=np.int64)
        self.top = [list(map(int, vanish.top_word(P, S, R, c)))
                    for c in range(S)]
        self.bsyn = np.array([self._syndrome(w) for w in self.top],
                             dtype=np.int64)
        flip = [(pow(x, 15, P) + pow(x, 31, P)) % P for x in self.dom]
        flip[0] = (flip[0] - 4) % P
        flip[16] = (flip[16] + 4) % P
        self.flip = flip
        self.flip_syn = np.array(self._syndrome(flip), dtype=np.int64)

    def _syndrome(self, w):
        """The vs syndrome through the authority (matches the moment
        pairing the engine's cloud rows implement)."""
        return [int(x) for x in self.eng.space.syndrome([int(v) for v in w])]

    def syndrome_batch(self, W):
        """Syndromes for a word matrix [N, s] as one matmul (P4): the
        syndrome map is linear, so the matrix assembled from unit-delta
        authority calls converts the per-word pyo3 loop into numpy."""
        W = np.asarray(W, dtype=np.int64) % P
        lo, hi = W & 0xFFFF, W >> 16
        return ((lo @ self.dsyn) % P + (((hi @ self.dsyn) % P) << 16)) % P

    def word(self, b):
        return [int(x) for x in
                vanish.word_from_syndrome(P, self.dom, R, [int(v) for v in b])]

    def lattice(self, mmax):
        return [(pow(self.zeta, a, P) * m) % P
                for a in range(S) for m in range(1, mmax + 1)]


def gates(cell):
    # the theorem pin at THIS cell: the (32, 15) top word of class c
    # has every agreement exactly 16, so each of its N_c(32, 16) listed
    # codewords contributes C(16, 16) = 1 sixteen-subset to the cut —
    # |Z(b_top)| = the GS class size, exactly
    t0 = time.time()
    pin = int(vanish.gs_class_counts(S, R)[1])
    got = int(cell.eng.pool_cut_counts(
        np.array([cell.bsyn[1]], dtype=np.int64))[0])
    assert got == pin, f"gate: top-word cut {got} != N_1(32,16) = {pin}"
    print(f"  gate: top-word cut = N_1(32,16) = {pin:,} reproduced over "
          f"{cell.eng.total:,} rows ({time.time() - t0:.0f}s)", flush=True)
    t0 = time.time()
    l_flip = exact_L(cell.dom, cell.flip)
    assert l_flip == TIER, f"gate: record decode {l_flip} != {TIER}"
    print(f"  gate: sign-flip record L = {TIER} reproduced "
          f"({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------------------
# Pool generators: one round's candidates for a stratum, as syndrome
# matrices [n, 17]. Leaders and extremizer seeds perturb in-shape.

class Stratum:
    """A rank-3 corner. Pools carry per-row draw parameters so leaders
    stay parameterized and perturbation re-draws weights WITHIN the
    stratum shape -- a leader never drifts to a deeper corner."""

    def __init__(self, name, cell, seed):
        self.name = name
        self.cell = cell
        self.rng = np.random.default_rng(seed)
        self.leaders = []   # [(L, meta)] best-first
        self.drawn = 0

    def draw(self, n):
        """-> (syndromes [n, 17], meta list)."""
        raise NotImplementedError

    def perturb(self, meta, n):
        raise NotImplementedError

    def assemble(self, metas):
        raise NotImplementedError

    def round_pool(self, n):
        b, meta = self.draw(n - n // 4)
        parts, metas = [b], list(meta)
        seeds = [m for _, m in self.leaders[:4]]
        if seeds:
            per = max(1, (n // 4) // len(seeds))
            for m in seeds:
                pm = self.perturb(m, per)
                parts.append(self.assemble(pm))
                metas += pm
        self.drawn += sum(x.shape[0] for x in parts)
        return np.vstack(parts) % P, metas

    def _weights(self, shape, lattice_frac=0.5, mmax=8):
        """Mixed weight draws: lattice values with probability
        lattice_frac, uniform field values otherwise."""
        lam = np.array(self.cell.lattice(mmax), dtype=np.int64)
        pick = self.rng.random(shape) < lattice_frac
        w = self.rng.integers(1, P, shape)
        w[pick] = lam[self.rng.integers(0, len(lam), int(pick.sum()))]
        return w


class ThreeSpikes(Stratum):
    """S1: three syndrome spikes, positions uniform over C(17,3).
    meta = (positions tuple, weights tuple)."""

    def draw(self, n):
        pos = np.array([self.rng.choice(17, 3, replace=False)
                        for _ in range(n)])
        w = self._weights((n, 3))
        meta = [(tuple(int(x) for x in p), tuple(int(x) for x in ww))
                for p, ww in zip(pos, w)]
        return self.assemble(meta), meta

    def assemble(self, metas):
        b = np.zeros((len(metas), 17), dtype=np.int64)
        for i, (pos, w) in enumerate(metas):
            b[i, list(pos)] = list(w)
        return b

    def perturb(self, meta, n):
        pos, w = meta
        out = []
        for _ in range(n):
            p2, w2 = list(pos), list(w)
            slot = int(self.rng.integers(0, 3))
            if self.rng.random() < 0.2:
                free = [j for j in range(17) if j not in p2]
                p2[slot] = int(self.rng.choice(free))
            else:
                w2[slot] = int(self._weights((1,), lattice_frac=0.8)[0])
            out.append((tuple(p2), tuple(w2)))
        return out


class BasePlusDeltas(Stratum):
    """Shared shape for S2/S3/S4/Sf: a base syndrome plus weighted
    value deltas at drawn domain sites. meta = (base index, site
    index, weights tuple)."""

    def __init__(self, name, cell, seed, bases, sites):
        super().__init__(name, cell, seed)
        self.bases = np.asarray(bases, dtype=np.int64)
        self.sites = np.asarray(sites, dtype=np.int64)

    def draw(self, n):
        bi = self.rng.integers(0, len(self.bases), n)
        si = self.rng.integers(0, len(self.sites), n)
        w = self._weights((n, self.sites.shape[1]))
        meta = [(int(b), int(s), tuple(int(x) for x in ww))
                for b, s, ww in zip(bi, si, w)]
        return self.assemble(meta), meta

    def assemble(self, metas):
        bi = np.array([m[0] for m in metas])
        si = np.array([m[1] for m in metas])
        w = np.array([m[2] for m in metas], dtype=np.int64)
        b = self.bases[bi].copy()
        site = self.sites[si]
        for slot in range(site.shape[1]):
            b = (b + w[:, slot:slot + 1]
                 * self.cell.dsyn[site[:, slot]]) % P
        return b

    def perturb(self, meta, n):
        bi, si, w = meta
        out = []
        for _ in range(n):
            b2, s2, w2 = bi, si, list(w)
            r = self.rng.random()
            if r < 0.15:
                s2 = int(self.rng.integers(0, len(self.sites)))
            elif r < 0.25 and len(self.bases) > 1:
                b2 = int(self.rng.integers(0, len(self.bases)))
            else:
                slot = int(self.rng.integers(0, len(w2)))
                w2[slot] = int(self._weights((1,), lattice_frac=0.8)[0])
            out.append((b2, s2, tuple(w2)))
        return out


def build_strata(cell):
    nonanti = [(i, j) for i in range(S) for j in range(i + 1, S)
               if j != i + 16]
    anti = [(i, i + 16) for i in range(16)]
    singles = [(i,) for i in range(S)]
    spike_bases = []
    for j in range(17):
        for l in range(1, 9):
            b = np.zeros(17, dtype=np.int64)
            b[j] = l
            spike_bases.append(b)
    return [
        ThreeSpikes("S1-three-spikes", cell, seed=11),
        BasePlusDeltas("S2-top+nonantipodal-pair", cell, 12,
                       cell.bsyn, nonanti),
        BasePlusDeltas("S3-top+single-delta", cell, 13,
                       cell.bsyn, singles),
        BasePlusDeltas("S4-spike+antipodal-pair", cell, 14,
                       spike_bases, anti),
        BasePlusDeltas("Sf-signflip+third-delta", cell, 15,
                       cell.flip_syn[None, :], singles),
    ]


# ---------------------------------------------------------------------------

def classify(cell, b):
    """Rank-2 family membership of a syndrome (the base cell's smoke
    run showed the general-weight strata contain classified members)."""
    bv = [int(x) % P for x in b]
    if sum(1 for x in bv if x) <= 2:
        return "two-spike"
    for c in range(S):
        base = [int(x) for x in cell.bsyn[c]]
        for i in range(16):
            span = [base, [int(x) for x in cell.dsyn[i]],
                    [int(x) for x in cell.dsyn[i + 16]]]
            red = vanish.reduce_mod_span([bv], span, P)
            if all(int(x) % P == 0 for x in red[0]):
                return f"top(c={c})+pair(i={i})"
    return "novel"


def run_stratum(cell, st, pool_n, max_rounds, mult_budget=192,
                log=print):
    """One stratum to saturation. The cut rung prunes what it can
    (L <= cut/17 rules a candidate out entirely) and RANKS the rest;
    the top-based strata sit on an ~N_c(32,16)-sized cut plateau where
    the bound is loose, so at most mult_budget cut-ranked candidates
    per round proceed to the mult rung — a declared cap, logged and
    reported, not a silent one."""
    best_l, best_b, best_m, dry, rounds, hits = 0, None, None, 0, 0, []
    n_mult = n_exact = 0
    while dry < DRY and rounds < max_rounds:
        rounds += 1
        pool, metas = st.round_pool(pool_n)
        cuts = cell.eng.pool_cut_counts(pool)
        thresh = max(best_l, 1)
        cand = np.flatnonzero(
            (cuts / SHOWER > thresh) | (cuts / SHOWER >= TIER))
        cand = cand[np.argsort(cuts[cand])[::-1]][:mult_budget]
        improved = False
        if len(cand):
            words = [cell.word(pool[i]) for i in cand]
            mults = gpu_pool_counts(P, cell.dom, words, K, T)
            n_mult += len(cand)
            for i, w, m in zip(cand, words, mults):
                if m / MULT_FLOOR <= best_l and m / MULT_FLOOR < TIER:
                    continue
                l = exact_L(cell.dom, w)
                n_exact += 1
                if l > best_l:
                    best_l, best_b = l, pool[i].copy()
                    best_m, improved = metas[int(i)], True
                if l >= TIER:
                    hits.append({"L": l, "cut": int(cuts[i]),
                                 "family": classify(cell, pool[i]),
                                 "meta": repr(metas[int(i)]),
                                 "syndrome": [int(x) for x in pool[i]]})
        if improved:
            st.leaders = sorted(
                st.leaders + [(best_l, best_m)], key=lambda x: -x[0])[:4]
            dry = 0
        else:
            dry += 1
        log(f"    round {rounds}: pool {pool.shape[0]}, "
            f"{len(cand)} to mult rung (budget {mult_budget}), "
            f"best {best_l}, dry {dry}", flush=True)
    return {
        "stratum": st.name, "rounds": rounds, "drawn": st.drawn,
        "mult_budget_per_round": mult_budget,
        "mult_screens": n_mult, "exact_decodes": n_exact,
        "best_L": best_l,
        "best_family": classify(cell, best_b) if best_b is not None
        else None,
        "best_meta": repr(best_m) if best_m is not None else None,
        "best_syndrome": [int(x) for x in best_b]
        if best_b is not None else None,
        "gap_vs_tier": TIER - best_l, "tier_hits": hits,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="rank3_out")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--pool", type=int, default=8192)
    ap.add_argument("--rounds", type=int, default=40)
    a = ap.parse_args()
    print(f"GPU: {GPU}", flush=True)
    cell = Cell()
    gates(cell)
    if a.gate:
        print("GATES PASS")
        return
    results = []
    for st in build_strata(cell):
        print(f"  {st.name}: pools of {a.pool}, dry after {DRY}",
              flush=True)
        res = run_stratum(cell, st, a.pool, a.rounds)
        print(f"    -> best L = {res['best_L']} "
              f"({res['best_family']}), gap {res['gap_vs_tier']}, "
              f"{res['drawn']:,} drawn / {res['exact_decodes']} exact, "
              f"{len(res['tier_hits'])} tier hits", flush=True)
        results.append(res)
    os.makedirs(a.out, exist_ok=True)
    payload = {
        "campaign": "rank3-falsification", "arm": "B-gpu",
        "cell": {"p": P, "s": S, "k": K, "t": T, "rank2_tier": TIER},
        "method": "seeded pool search, loop-until-dry (DRY=3); ladder "
                  "cut/17 -> mult/136 -> exact gpu_list_size",
        "pool": a.pool, "max_rounds": a.rounds,
        "results": results,
    }
    fn = os.path.join(a.out, "armB_32_15_17.json")
    json.dump(payload, open(fn, "w"), indent=1)
    print(f"payload written: {fn}")
    novel_over = [h for r in results for h in r["tier_hits"]
                  if h["family"] == "novel" and h["L"] > TIER]
    print("PREDICTION 1 (no rank-3 word above the rank-2 tier): "
          + ("REFUTED" if novel_over else "HOLDS"))


if __name__ == "__main__":
    main()
