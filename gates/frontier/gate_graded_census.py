"""The graded D_b census — pinning the graded-rigidity hypothesis
(2026-08-09; the box result PR #63 is conditional on exactly this).

MEASURED OBJECT. For a word w at cell (s, k), stratum l, a REALIZED
partial core is an l-subset Y of the folded slots whose derived word
psi_Y is matched by some rank-k' = k - 2l member (gamma, eta) on
m >= k' + 1 available points; its GRADED SURPLUS is a = m - k'.
The RigidityInterface hypothesizes: beyond a bounded cap, at most
one realized core per stratum, at every l (the surplus a = t - k is
l-independent). Measured basis before this census: two small cells,
caps 2-4. The census measures R^(l)(a) tables, member
multiplicities, and locations across a cell ladder.

ENGINES.
- rank-1 (l = kod, k' = 1): a realized core's members are the
  pencil parameters alpha, so the census is bucket statistics of
  psi_Y — vectorized over batched cores (barycentric channel
  interpolation, Fermat batch inverses, bucket sizes by global-id
  run counting). Exhaustive at (16,7)/(32,15); sampled uniform
  cores plus exhaustive arithmetic-progression (dilation-aligned)
  cores at (64,31)/(128,63).
- rank-3 (l = kod - 1): consistent 4-subsets by vectorized 4x4
  mod-p determinants; members solved and deduped per core.
  Exhaustive at (16,7)/(32,15).
- ranks 5, 7 at (16,7): plain per-subset enumeration (tiny).

CROSS-PINS. (16,7) flip: D_b(2) events = 128 and (32,15) top/flip/
spiked/rand = 54,472 / 28,348 / 28,348 / 28 (gate_comp_suppression);
a 50-core differential self-test of the vectorized kernel against a
scalar recompute.

OUTPUT. data/graded-dbcensus/{card.json, results.json}; verdict
tables: max graded surplus per (cell, word, l), realized-core
counts/rates by surplus, structured-vs-sampled rates at scale.
"""

GATE = {
    "labels": ["eng:gradedcensus"],
    "notes": "realized partial cores by graded surplus across the "
             "cell ladder — the graded-rigidity hypothesis's data",
    "status": "FRONTIER",
    "runtime": "cpu-30min",
    "datasets": ["graded-dbcensus"],
    "instruments": ["vanish"],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_graded_census.py",
}

import functools
import json
import math
import os
import random
import time
from collections import Counter
from itertools import combinations
import numpy as np
import vanish

print = functools.partial(print, flush=True)
t0 = time.time()
checks = []
random.seed(17)
rng = np.random.default_rng(17)


def check(msg, ok):
    checks.append(ok)
    print(("  PASS  " if ok else "  FAIL  ") + msg)


def vpow(a, e, p):
    """Elementwise a^e mod p on int64 arrays (products < p^2 < 2^63)."""
    r = np.ones_like(a)
    b = a % p
    while e:
        if e & 1:
            r = r * b % p
        b = b * b % p
        e >>= 1
    return r


def cell_data(p, s, k):
    n = s // 2
    dom = np.array([int(x) for x in vanish.subgroup(p, s)], dtype=np.int64)
    sq = dom[:n] * dom[:n] % p
    return n, dom, sq


def channels(p, s, w, dom):
    n = s // 2
    i2 = pow(2, p - 2, p)
    we = (w[:n] + w[n:]) * i2 % p
    wo = (w[:n] - w[n:]) % p * vpow(2 * dom[:n] % p, p - 2, p) % p
    return we, wo


def word_battery(p, s, k, n_rand=2):
    t = k + 1
    top = np.array([int(x) % p for x in vanish.top_word(p, s, t, 0)],
                   dtype=np.int64)
    flip = top.copy()
    flip[0] = (-flip[0]) % p
    flip[s // 2] = (-flip[s // 2]) % p
    spiked = top.copy()
    spiked[0] = (spiked[0] - 4) % p
    spiked[s // 2] = (spiked[s // 2] + 4) % p
    out = [("top", top), ("flip", flip), ("spiked", spiked)]
    for i in range(n_rand):
        out.append((f"rand{i}", rng.integers(0, p, s, dtype=np.int64)))
    return out


# ------------------------------------------------------------------
# rank-1 kernel: batched psi_Y + bucket statistics
# ------------------------------------------------------------------
def rank1_batch(p, s, k, w, dom, sq, we, wo, cores):
    """Bucket-size histogram over psi_Y values for a batch of cores
    (B x kod slot-index array). Returns (surplus histogram Counter
    {a: #buckets with graded surplus a >= 1}, realized-core row
    indices at surplus >= 2, per-row max surplus array)."""
    n = s // 2
    B, ell = cores.shape
    yv = sq[cores]                                   # B x ell
    weY, woY = we[cores], wo[cores]
    # barycentric weights: wgt_i = prod_{j != i} (yv_i - yv_j)^{-1}
    wgt = np.ones_like(yv)
    for i in range(ell):
        for j in range(ell):
            if i != j:
                wgt[:, i] = wgt[:, i] * ((yv[:, i] - yv[:, j]) % p) % p
    wgt = vpow(wgt, p - 2, p)
    SEN = p  # sentinel base: real values are < p
    PSI = np.empty((B, 2 * n), dtype=np.int64)
    for c in range(n):
        y = int(sq[c])
        d = (y - yv) % p                             # B x ell
        P = np.ones(B, dtype=np.int64)
        for j in range(ell):
            P = P * d[:, j] % p
        inv_d = vpow(d, p - 2, p)
        g = np.zeros(B, dtype=np.int64)
        h = np.zeros(B, dtype=np.int64)
        for i in range(ell):
            li = P * inv_d[:, i] % p * wgt[:, i] % p
            g = (g + weY[:, i] * li) % p
            h = (h + woY[:, i] * li) % p
        iV = vpow(P, p - 2, p)
        for lift, col in ((c, 2 * c), (c + n, 2 * c + 1)):
            x = int(dom[lift])
            val = (int(w[lift]) - g - x * h) % p * iV % p
            # cores containing slot c have P = 0 -> iV garbage; mask
            # with a per-column sentinel that can never collide
            PSI[:, col] = np.where(P != 0, val, SEN + col)
    S = np.sort(PSI, axis=1)
    # global bucket ids: row * BIG + value (value < p + 2n)
    BIG = 1 << 40
    flat = (np.arange(B, dtype=np.int64)[:, None] * BIG + S).ravel()
    ids, counts = np.unique(flat, return_counts=True)
    real = (ids % BIG) < p
    ids, counts = ids[real], counts[real]
    surplus = counts - 1                              # graded surplus
    hist = Counter(surplus[surplus >= 1].tolist())
    heavy = surplus >= 2
    realized_rows = np.unique(ids[heavy] // BIG)
    row_max = np.zeros(B, dtype=np.int64)
    np.maximum.at(row_max, ids // BIG, surplus)
    return hist, realized_rows, row_max


def rank1_scalar(p, s, k, w, dom, sq, we, wo, core):
    """Reference recompute for one core (the differential self-test)."""
    n = s // 2
    vals = []
    Y = [int(sq[c]) for c in core]
    for c in range(n):
        if c in core:
            continue
        y = int(sq[c])
        g = h = 0
        for i, ci in enumerate(core):
            li = 1
            for j, cj in enumerate(core):
                if i != j:
                    li = li * (y - int(sq[cj])) % p \
                        * pow((int(sq[ci]) - int(sq[cj])) % p, p - 2, p) % p
            g = (g + int(we[ci]) * li) % p
            h = (h + int(wo[ci]) * li) % p
        V = 1
        for yv in Y:
            V = V * (y - yv) % p
        iV = pow(V, p - 2, p)
        for lift in (c, c + n):
            vals.append((int(w[lift]) - g - int(dom[lift]) * h) % p
                        * iV % p)
    return vals


# ------------------------------------------------------------------
# higher-rank engine: consistent (k'+1)-subsets, members, surpluses
# ------------------------------------------------------------------
def higher_rank_core(p, s, k, ell, w, dom, sq, we, wo, core):
    """Members through one partial core at rank k' = k - 2l: solve
    every consistent (k'+1)-subset, dedupe, return the multiset of
    member graded surpluses (m - k' for m >= k' + 1)."""
    n = s // 2
    kev, kod = (k + 1) // 2, (k - 1) // 2
    kp = k - 2 * ell
    dge, dgo = kev - ell, kod - ell            # gamma / eta degrees
    Y = [int(sq[c]) for c in core]
    avail = [j for j in range(s) if j % n not in core]

    def lag(y):
        g = h = 0
        for i, ci in enumerate(core):
            li = 1
            for j, cj in enumerate(core):
                if i != j:
                    li = li * (y - int(sq[cj])) % p \
                        * pow((int(sq[ci]) - int(sq[cj])) % p, p - 2, p) % p
            g = (g + int(we[ci]) * li) % p
            h = (h + int(wo[ci]) * li) % p
        return g, h

    psi, rowsM = [], []
    for x_i in avail:
        y = int(sq[x_i % n])
        g, h = lag(y) if ell else (0, 0)
        V = 1
        for yv in Y:
            V = V * (y - yv) % p
        iV = pow(V, p - 2, p)
        psi.append((int(w[x_i]) - g - int(dom[x_i]) * h) % p * iV % p)
        x = int(dom[x_i])
        rowsM.append([pow(y, e, p) for e in range(dge)]
                     + [x * pow(y, e, p) % p for e in range(dgo)])
    N = len(avail)
    members = {}
    if kp == 3:
        candidates = _det4_candidates(p, rowsM, psi, N)
    else:
        candidates = combinations(range(N), kp + 1)
    for T in candidates:
        A = [[rowsM[i][j] for j in range(kp)] + [psi[i]] for i in T]
        # mod-p elimination; consistent iff the augmented system has
        # a solution (rank of [M|psi] == rank of M on T)
        M = [row[:] for row in A]
        piv, r = [], 0
        for col in range(kp + 1):
            sel = None
            for rr in range(r, kp + 1):
                if M[rr][col] % p:
                    sel = rr
                    break
            if sel is None:
                continue
            M[r], M[sel] = M[sel], M[r]
            inv = pow(M[r][col], p - 2, p)
            M[r] = [v * inv % p for v in M[r]]
            for rr in range(kp + 1):
                if rr != r and M[rr][col] % p:
                    M[rr] = [(a - M[rr][col] * b) % p
                             for a, b in zip(M[rr], M[r])]
            piv.append(col)
            r += 1
        if kp in piv or r < kp:
            continue                    # inconsistent or degenerate
        # back out the solution from the reduced system
        sol = [0] * kp
        for i, col in enumerate(piv):
            sol[col] = M[i][kp]
        vals = tuple(sum(rowsM[i][j] * sol[j] for j in range(kp)) % p
                     for i in range(N))
        members[vals] = sum(1 for i in range(N) if vals[i] == psi[i])
    return [m - kp for m in members.values() if m > kp]


_COMBO_CACHE = {}


def _det4_candidates(p, rowsM, psi, N):
    """Subsets T (|T| = 4) with det[M_T | psi_T] = 0 mod p — the
    consistency PRE-filter for rank 3, vectorized: 24-term Leibniz
    expansion over the stacked 4x4 matrices. Rank degeneracies are
    settled by the exact solver downstream."""
    from itertools import permutations
    key = (N, 4)
    if key not in _COMBO_CACHE:
        _COMBO_CACHE[key] = np.array(list(combinations(range(N), 4)),
                                     dtype=np.int64)
    combos = _COMBO_CACHE[key]
    A = np.array([row[:3] + [ps] for row, ps in zip(rowsM, psi)],
                 dtype=np.int64)                     # N x 4
    M = A[combos]                                    # nsub x 4 x 4
    det = np.zeros(len(combos), dtype=np.int64)
    for perm in permutations(range(4)):
        sign = 1
        for i in range(4):
            for j in range(i + 1, 4):
                if perm[i] > perm[j]:
                    sign = -sign
        term = np.ones(len(combos), dtype=np.int64)
        for i in range(4):
            term = term * M[:, i, perm[i]] % p
        det = (det + sign * term) % p
    return [tuple(t) for t in combos[det == 0].tolist()]


# ------------------------------------------------------------------
# core generators
# ------------------------------------------------------------------
def ap_cores(n, ell):
    """Arithmetic-progression (dilation-aligned) l-subsets of Z_n —
    the structured family the multiplicative-bucket words live on."""
    out = set()
    for a in range(n):
        for d in range(1, n):
            cs = tuple(sorted({(a + j * d) % n for j in range(ell)}))
            if len(cs) == ell:
                out.add(cs)
    return np.array(sorted(out), dtype=np.int64)


def sampled_cores(n, ell, m):
    picks = np.argsort(rng.random((m, n)), axis=1)[:, :ell]
    return np.sort(picks, axis=1).astype(np.int64)


# ------------------------------------------------------------------
# the census
# ------------------------------------------------------------------
results = {}

# --- small cells: exhaustive, ranks 1 and 3 (+ 5, 7 at (16,7))
for (p, s, k) in [(65537, 16, 7), (97, 16, 7), (65537, 32, 15)]:
    n, dom, sq = cell_data(p, s, k)
    kod = (k - 1) // 2
    print(f"\n=== ({s},{k}), p = {p}: exhaustive ===")
    for name, w in word_battery(p, s, k, n_rand=1 if s == 32 else 2):
        we, wo = channels(p, s, w, dom)
        cell_res = {}
        # rank 1, exhaustive
        cores = np.array(list(combinations(range(n), kod)), dtype=np.int64)
        hist, realized, _ = rank1_batch(p, s, k, w, dom, sq, we, wo, cores)
        db2 = sum(v for a, v in hist.items() if a >= 1)
        cell_res[f"l={kod} (k'=1)"] = {
            "cores": len(cores), "surplus_hist": dict(sorted(hist.items())),
            "realized>=2": int(len(realized)),
            "db2_events_old_units": db2,
        }
        # higher ranks
        rank_list = [kod - 1] + ([kod - 2, kod - 3] if s == 16 else [])
        for ell in rank_list:
            if ell < 0:
                continue
            kp = k - 2 * ell
            agg, nreal = Counter(), 0
            for core in combinations(range(n), ell):
                sur = higher_rank_core(p, s, k, ell, w, dom, sq, we, wo,
                                       core)
                agg.update(sur)
                nreal += any(a >= 2 for a in sur)
            cell_res[f"l={ell} (k'={kp})"] = {
                "cores": math.comb(n, ell),
                "surplus_hist": dict(sorted(agg.items())),
                "realized>=2": nreal,
            }
        results[f"({s},{k})@{p}/{name}"] = cell_res
        caps = {kk: max(v["surplus_hist"], default=0)
                for kk, v in cell_res.items()}
        print(f"  {name}: caps by stratum {caps}")

# cross-pins against gate_comp_suppression (old units: bucket >= 2
# events = surplus >= 1 buckets at rank 1)
pins = {("(16,7)@65537/flip", 128), ("(32,15)@65537/top", 54472),
        ("(32,15)@65537/flip", 28348), ("(32,15)@65537/spiked", 28348)}
for key, want in sorted(pins):
    kod_key = [k for k in results.get(key, {}) if "k'=1" in k]
    got = results[key][kod_key[0]]["db2_events_old_units"] if kod_key else -1
    check(f"cross-pin {key}: rank-1 heavy events {got} == {want}",
          got == want)

# differential self-test of the vectorized kernel
p, s, k = 65537, 32, 15
n, dom, sq = cell_data(p, s, k)
kod = (k - 1) // 2
w = dict(word_battery(p, s, k))["spiked"]
we, wo = channels(p, s, w, dom)
test_cores = sampled_cores(n, kod, 50)
hist_v, _, row_max = rank1_batch(p, s, k, w, dom, sq, we, wo, test_cores)
ok = True
for i in range(50):
    vals = rank1_scalar(p, s, k, w, dom, sq, we, wo,
                        set(test_cores[i].tolist()))
    ref_max = max((c - 1 for c in Counter(vals).values()), default=0)
    ok &= ref_max == int(row_max[i])
check("differential self-test: vectorized kernel == scalar recompute "
      "on 50 random cores", ok)

# --- scale cells: rank-1 sampled + AP-structured
SCALE = [(65537, 64, 31, 300_000, ("top", "flip", "spiked", "rand0")),
         (65537, 128, 63, 100_000, ("top", "spiked", "rand0"))]
for p, s, k, B, names in SCALE:
    n, dom, sq = cell_data(p, s, k)
    kod = (k - 1) // 2
    print(f"\n=== ({s},{k}), p = {p}: rank-1 sampled B={B} + AP cores ===")
    aps = ap_cores(n, kod)
    for name, w in word_battery(p, s, k, n_rand=1):
        if name not in names:
            continue
        we, wo = channels(p, s, w, dom)
        t1 = time.time()
        smp = sampled_cores(n, kod, B)
        hist_s, real_s, _ = rank1_batch(p, s, k, w, dom, sq, we, wo, smp)
        hist_a, real_a, _ = rank1_batch(p, s, k, w, dom, sq, we, wo, aps)
        cap_s = max(hist_s, default=0)
        cap_a = max(hist_a, default=0)
        results[f"({s},{k})@{p}/{name}"] = {
            "sampled": {"B": B, "surplus_hist": dict(sorted(hist_s.items())),
                        "realized>=2": int(len(real_s)),
                        "rate>=2": len(real_s) / B},
            "ap_structured": {"count": int(len(aps)),
                              "surplus_hist": dict(sorted(hist_a.items())),
                              "realized>=2": int(len(real_a)),
                              "rate>=2": len(real_a) / len(aps)},
        }
        print(f"  {name}: sampled cap a={cap_s}, realized>=2 "
              f"{len(real_s)}/{B} ({len(real_s)/B:.2e}); AP cap a={cap_a}, "
              f"realized {len(real_a)}/{len(aps)} "
              f"({len(real_a)/len(aps):.2e})  [{time.time()-t1:.0f}s]")

# ------------------------------------------------------------------
# card + results per the data doctrine
# ------------------------------------------------------------------
outdir = os.path.join(os.path.dirname(__file__), "..", "..", "data",
                      "graded-dbcensus")
os.makedirs(outdir, exist_ok=True)
with open(os.path.join(outdir, "results.json"), "w") as f:
    json.dump(results, f, indent=1, default=int)
card = {
    "name": "graded-dbcensus",
    "description": "Realized partial cores by graded surplus a = m - k' "
        "across the cell ladder (16,7)/(32,15) exhaustive ranks k'=1..7, "
        "(64,31)/(128,63) rank-1 sampled + AP-structured cores; word "
        "battery top/flip/spiked/random, two primes at (16,7). The "
        "empirical basis of the graded bucket-rigidity hypothesis "
        "(RigidityInterface, vanish PR #63): surplus cap and realized-"
        "core rates vs the box loss-map's ~36-bit headroom.",
    "created": "2026-08-09",
    "instrument": "gates/frontier/gate_graded_census.py (vectorized "
        "barycentric rank-1 kernel, differential-self-tested; "
        "consistent-subset engine at higher rank; cross-pinned against "
        "gate_comp_suppression event counts)",
    "parameters": {"cells": "(16,7)x2primes, (32,15), (64,31), (128,63)",
                   "p": [65537, 97], "sample_sizes": {"64": 300000,
                                                      "128": 100000}},
    "schema": "results.json: {cell@p/word: {stratum: {surplus_hist "
        "{a: buckets}, realized>=2, ...}}}; scale cells split "
        "sampled/ap_structured with rates",
    "verification": "cross-pins vs gate_comp_suppression (128/54472/"
        "28348/28348); 50-core differential kernel test; coverage "
        "caveat: scale cells rank-1 only, sampled (rates not exact "
        "counts); higher-rank at scale rests on the small-cell "
        "l-independence + gate_graded_pencils class profiles",
    "files": "results.json",
}
with open(os.path.join(outdir, "card.json"), "w") as f:
    json.dump(card, f, indent=1)
print(f"\ncard + results written to {os.path.normpath(outdir)}")

print(f"\n{'ALL PASS' if all(checks) else 'FAILURES'} "
      f"({len(checks)} checks, {time.time() - t0:.0f}s)")
