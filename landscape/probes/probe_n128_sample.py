"""Probe: S3 of the N(128) out-of-sample check -- backward-sampled
membership census at level 64.

Plan (journal 2026-07-28): rebuild the S2 skeleton DP keeping every
layer, draw uniform budget-passing (skeleton, parity) pairs by
backward sampling, push each through the exact membership criterion
(M1 linear congruence from the eighth-integral alpha table, M2 box,
M3 realizations + exact check in Z[zeta_64]), and estimate
N(128) = (total budget pairs) x mean(solutions per pair) with a CLT
interval, against the pod-measured ground truth 3,758,482,820.

Gates at L = 32 before the level-64 run:
  A. DP totals == direct enumeration (skeletons in window, budget
     pairs, budget skeletons with >= 1 passing parity).
  B. Exhaustive criterion over all budget pairs, counting ALL
     realizations, must equal |solutions(32)| exactly.
  C. Sampler at L = 32: every sampled pair re-verifies budget and
     state; the sampled N-hat interval must cover the exact count.
"""
import json
import math
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, '../..')
from probe_membership import (AddressMachine, all_skeletons,
                              budget_parities, target_atoms,
                              box_ranges, realizations,
                              exact_solution, solutions)

GROUND_TRUTH_128 = 3_758_482_820
S2_TOTAL_64 = 106_495_542_464_222
S2_BUDGET_64 = 1_524_755_137_544
SEED = 20260728


# ---------------------------------------------------------------- alpha
def alpha8_table(L):
    """8 x alpha_j as integer vectors (denominator law: denom | 8)."""
    am = AddressMachine(L)
    A8 = np.zeros((L - 1, am.k), dtype=np.int64)
    maxerr = 0.0
    for j in range(1, L):
        vj = math.gcd(j, L)
        m = am.pinv @ (am.atom_logs[j] - vj * am.atom_logs[1])
        snapped = np.rint(8 * m)
        maxerr = max(maxerr, float(np.max(np.abs(snapped - 8 * m))) / 8)
        A8[j - 1] = snapped.astype(np.int64)
    return A8, maxerr


# ------------------------------------------------------------------- DP
def dp_layers(L):
    """layers[e] = counts after slots 1..e over states
    (T mod L, |P| mod 2, vsum, used); layers[0] = delta at origin."""
    half = L // 2
    nV = sum(2 * math.gcd(e, L) for e in range(1, half)) + 1
    f = np.zeros((L, 2, nV, half + 1), dtype=np.uint64)
    f[0, 0, 0, 0] = 1
    layers = [f]
    for e in range(1, half):
        v = math.gcd(e, L)
        g = f.copy()                                   # skip
        r = np.roll(f, 2 * e, axis=0)[:, ::-1]         # pair
        g[:, :, 2 * v:, 2:] += r[:, :, :nV - 2 * v, :half - 1]
        r = np.roll(f, e, axis=0)                      # half-slot
        g[:, :, v:, 1:] += r[:, :, :nV - v, :half]
        layers.append(g)
        f = g
    return layers


def pass_combos(L, layers):
    """All passing final-state combos (sp, pi, T, pbar, vsum, used, w)."""
    half, lg = L // 2, int(math.log2(L))
    fl = layers[-1]
    combos = []
    for sp in (0, 1):
        used = half - sp
        for pi in (0, 1):
            for T in range(L):
                for pbar in (0, 1):
                    eps = (-1) ** (pbar + sp + pi)
                    t2 = T if eps == -1 else (T + half) % L
                    if t2 % L == 0:
                        continue
                    vs = half * (lg - 2) + math.gcd(t2, L) - half * sp
                    if not 0 <= vs < fl.shape[2]:
                        continue
                    w = int(fl[T, pbar, vs, used])
                    if w:
                        combos.append((sp, pi, T, pbar, vs, used, w))
    return combos


def dp_totals(L, layers, combos):
    half = L // 2
    fl = layers[-1]
    window = sum(int(fl[:, :, :, half - sp].sum()) for sp in (0, 1))
    pairs = sum(c[6] for c in combos)
    groups = defaultdict(int)
    for sp, pi, T, pbar, vs, used, w in combos:
        groups[(sp, T, pbar, vs, used)] = w
    skels = sum(groups.values())
    return window, pairs, skels


# -------------------------------------------------------------- sampler
def sample_pairs(L, layers, combos, n, rng):
    """n uniform budget-passing (skeleton, parity) pairs by backward
    sampling; returns (choice matrix, sp, pi) with per-slot choices
    0 = skip, 1 = pair, 2 = half-slot."""
    half = L // 2
    w = np.array([c[6] for c in combos], dtype=np.float64)
    idx = rng.choice(len(combos), size=n, p=w / w.sum())
    cols = np.array(combos, dtype=np.int64)[idx]
    sp, pi = cols[:, 0], cols[:, 1]
    T, pbar, vs, used = cols[:, 2], cols[:, 3], cols[:, 4], cols[:, 5]
    choice = np.zeros((n, half - 1), dtype=np.int8)
    for e in range(half - 1, 0, -1):
        f = layers[e - 1].astype(np.float64)
        v = math.gcd(e, L)
        w0 = f[T, pbar, vs, used]
        Tp, Th = (T - 2 * e) % L, (T - e) % L
        okP = (vs >= 2 * v) & (used >= 2)
        wP = np.where(okP, f[Tp, 1 - pbar,
                             np.where(okP, vs - 2 * v, 0),
                             np.where(okP, used - 2, 0)], 0.0)
        okH = (vs >= v) & (used >= 1)
        wH = np.where(okH, f[Th, pbar,
                             np.where(okH, vs - v, 0),
                             np.where(okH, used - 1, 0)], 0.0)
        tot = w0 + wP + wH
        assert (tot > 0).all(), f"dead state at slot {e}"
        u = rng.random(n) * tot
        ch = (u >= w0).astype(np.int8) + (u >= w0 + wP).astype(np.int8)
        isP, isH = ch == 1, ch == 2
        T = np.where(isP, Tp, np.where(isH, Th, T))
        pbar = np.where(isP, 1 - pbar, pbar)
        vs = vs - isP * 2 * v - isH * v
        used = used - isP * 2 - isH
        choice[:, e - 1] = ch
    assert not (T.any() or pbar.any() or vs.any() or used.any())
    return choice, sp, pi


# ------------------------------------------------------------ criterion
def count_realizations(L, p_, h_, sp, pi, mi):
    return sum(1 for E in realizations(L, p_, h_, sp, mi, pi)
               if exact_solution(L, E))


def criterion_count(L, p_, h_, sp, pi, t2, A8):
    """Solutions carried by one budget pair: M1 -> M2 -> M3 count."""
    n = target_atoms(L, p_, h_, sp, t2)
    m8 = np.zeros(A8.shape[1], dtype=np.int64)
    for j, c in n.items():
        if c:
            m8 += c * A8[(j % L) - 1]
    if np.any(m8 % 8):
        return 0                                       # M1
    m = m8 // 8
    rng_ = box_ranges(L, h_)
    if not all(rng_[c][0] <= m[c - 1] <= rng_[c][1] for c in rng_):
        return 0                                       # M2
    return count_realizations(L, p_, h_, sp, pi, tuple(int(x) for x in m))


def batch_criterion(L, choice, sp, pi, A8, progress=None):
    """Vectorized M1+M2 over sampled pairs; exact M3 on survivors.
    Returns X = solutions per pair, plus (m1_pass, m2_pass) tallies."""
    n, half = choice.shape[0], L // 2
    lg, quarter = int(math.log2(L)), L // 4
    isP, isH = choice == 1, choice == 2
    slots = np.arange(1, half)
    T = (2 * (isP * slots).sum(1) + (isH * slots).sum(1)) % L
    p = isP.sum(1)
    eps = np.where((p + sp + pi) % 2 == 0, 1, -1)
    t2 = np.where(eps == -1, T, (T + half) % L).astype(np.int64)
    assert (t2 % L != 0).all()
    vs = 2 * (isP * np.gcd(slots, L)).sum(1) + (isH * np.gcd(slots, L)).sum(1)
    assert (half * (lg - 2) + np.gcd(t2, L) == vs + half * sp).all(), \
        "sampled pair fails budget"
    # atom exponent matrix of C = (L/4)(1 - zeta^{t2}) / R0
    N = np.zeros((n, L - 1), dtype=np.int16)
    N[:, half - 1] += (lg - 2) - sp.astype(np.int16)
    N[np.arange(n), t2 - 1] += 1
    for e in range(1, half):
        N[isP[:, e - 1], (2 * e) % L - 1] -= 1
        N[isH[:, e - 1], e - 1] -= 1
    m8 = np.zeros((n, A8.shape[1]), dtype=np.int64)
    for lo in range(0, n, 100_000):
        hi = min(lo + 100_000, n)
        blk = N[lo:hi].astype(np.float64) @ A8.astype(np.float64)
        m8[lo:hi] = np.rint(blk).astype(np.int64)
        assert np.max(np.abs(blk - m8[lo:hi])) < 1e-6
    ok = (m8 % 8 == 0).all(1)
    m1_pass = int(ok.sum())
    m = m8 // 8
    for c in range(1, quarter):
        lo = -isH[:, half - c - 1].astype(np.int64)
        hi = isH[:, c - 1].astype(np.int64)
        ok &= (m[:, c - 1] >= lo) & (m[:, c - 1] <= hi)
    m2_pass = int(ok.sum())
    X = np.zeros(n, dtype=np.int64)
    surv = np.flatnonzero(ok)
    for k, i in enumerate(surv):
        p_ = tuple(slots[isP[i]])
        h_ = tuple(slots[isH[i]])
        X[i] = count_realizations(L, p_, h_, int(sp[i]), int(pi[i]),
                                  tuple(int(x) for x in m[i]))
        if progress and (k + 1) % progress == 0:
            print(f"    ... M3 {k + 1}/{len(surv)}", flush=True)
    return X, m1_pass, m2_pass


def estimate(pairs_total, X, z=1.96):
    mean, std = X.mean(), X.std(ddof=1)
    nhat = pairs_total * mean
    half_ci = z * pairs_total * std / math.sqrt(len(X))
    return nhat, half_ci


# ----------------------------------------------------------------- main
def main():
    rng = np.random.default_rng(SEED)
    out = {"seed": SEED}

    print("== alpha tables ==", flush=True)
    A8_32, err32 = alpha8_table(32)
    A8_64, err64 = alpha8_table(64)
    print(f"snap error: L=32 {err32:.2e}, L=64 {err64:.2e}", flush=True)
    assert err32 < 1e-9 and err64 < 1e-9
    out["alpha_snap_err"] = {"32": err32, "64": err64}

    # ---------------- gates at L = 32
    print("== gate A: DP totals at L=32 vs direct enumeration ==",
          flush=True)
    layers32 = dp_layers(32)
    combos32 = pass_combos(32, layers32)
    window32, pairs32, skels32 = dp_totals(32, layers32, combos32)
    d_window = d_pairs = d_skels = 0
    budget_pairs = []
    for sk in all_skeletons(32):
        d_window += 1
        bps = budget_parities(32, *sk)
        d_pairs += len(bps)
        d_skels += bool(bps)
        for pi, epsv, t2 in bps:
            budget_pairs.append((sk, pi, t2))
    print(f"window   DP {window32}  direct {d_window}", flush=True)
    print(f"pairs    DP {pairs32}  direct {d_pairs}", flush=True)
    print(f"skels    DP {skels32}  direct {d_skels}", flush=True)
    assert (window32, pairs32, skels32) == (d_window, d_pairs, d_skels)
    out["gate_A"] = {"window": window32, "pairs": pairs32,
                     "skeletons": skels32, "match": True}

    print("== gate B: exhaustive criterion count at L=32 ==", flush=True)
    exact32 = len(solutions(32))
    total = 0
    for k, (sk, pi, t2) in enumerate(budget_pairs):
        total += criterion_count(32, sk[0], sk[1], sk[2], pi, t2, A8_32)
        if (k + 1) % 100_000 == 0:
            print(f"  ... {k + 1}/{len(budget_pairs)}, running {total}",
                  flush=True)
    print(f"criterion total {total}  |solutions(32)| {exact32}  "
          f"MATCH: {total == exact32}", flush=True)
    assert total == exact32
    out["gate_B"] = {"criterion_total": total, "exact": exact32,
                     "match": True}

    print("== gate C: sampler at L=32 (n=200k) ==", flush=True)
    ch, sp, pi = sample_pairs(32, layers32, combos32, 200_000, rng)
    X32, m1p, m2p = batch_criterion(32, ch, sp, pi, A8_32)
    nhat32, ci32 = estimate(pairs32, X32)
    covered = abs(nhat32 - exact32) <= ci32
    print(f"m1 pass {m1p}, m2 pass {m2p}, hits {int((X32 > 0).sum())}",
          flush=True)
    print(f"N-hat(64) {nhat32:.1f} +- {ci32:.1f}  exact {exact32}  "
          f"COVERED: {covered}", flush=True)
    assert covered
    out["gate_C"] = {"n": 200_000, "nhat": nhat32, "ci95": ci32,
                     "exact": exact32, "covered": True}
    del layers32

    # ---------------- the level-64 run
    print("== L=64: DP (layers kept) ==", flush=True)
    layers64 = dp_layers(64)
    combos64 = pass_combos(64, layers64)
    window64, pairs64, skels64 = dp_totals(64, layers64, combos64)
    print(f"window {window64}  (S2: {S2_TOTAL_64})", flush=True)
    print(f"budget pairs {pairs64}  budget skeletons {skels64}  "
          f"(S2 budget: {S2_BUDGET_64})", flush=True)
    out["level64_totals"] = {"window": window64, "pairs": pairs64,
                             "skeletons": skels64,
                             "s2_window": S2_TOTAL_64,
                             "s2_budget": S2_BUDGET_64}

    n = 1_000_000
    print(f"== L=64: backward-sampling {n} pairs ==", flush=True)
    ch, sp, pi = sample_pairs(64, layers64, combos64, n, rng)
    del layers64
    print("== L=64: criterion ==", flush=True)
    X, m1p, m2p = batch_criterion(64, ch, sp, pi, A8_64, progress=2000)
    hits = int((X > 0).sum())
    print(f"m1 pass {m1p}, m2 pass {m2p}, hits {hits}, "
          f"solutions in sample {int(X.sum())}", flush=True)
    nhat, ci = estimate(pairs64, X)
    inside = abs(nhat - GROUND_TRUTH_128) <= ci
    rel = ci / nhat if nhat else float('inf')
    print(f"N-hat(128) = {nhat:,.0f} +- {ci:,.0f} "
          f"({100 * rel:.1f}% rel, 95% CI)", flush=True)
    print(f"ground truth {GROUND_TRUTH_128:,}  "
          f"INSIDE CI: {inside}", flush=True)
    out["level64_sample"] = {
        "n": n, "m1_pass": m1p, "m2_pass": m2p, "hits": hits,
        "sample_solutions": int(X.sum()), "nhat": nhat, "ci95": ci,
        "ground_truth": GROUND_TRUTH_128, "inside_ci": bool(inside)}

    with open("probe_n128_sample.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print("payload -> probe_n128_sample.json", flush=True)
    print(f"S3 VERDICT: {'PASS' if inside else 'FAIL'}", flush=True)


if __name__ == "__main__":
    main()
