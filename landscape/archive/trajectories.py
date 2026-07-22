"""Instrumented greedy trajectories — what the PATH to a local max looks like.

Endpoint probes (structure_probe, map_capacity) told us WHERE the extremizers
are (entropy-typical, beyond Johnson). This instruments the greedy climb itself,
recording at EVERY step the current word's full list structure:

    L        list size at the target radius
    e1H      Shannon entropy (bits) of e_1 over the agreement sets
    maxfr    largest e_1-class fraction  (1.0 = frozen bucket, ->0 = typical)
    dL       jump size of the accepted flip

Questions this answers (per step, not per endpoint):
  1. JUMP QUANTIZATION - are the dL increments quantized in orbit-sized quanta
     (16/32, dilation/Galois) = algebraic landscape, or small/geometric =
     structureless accretion?
  2. BUCKET TRANSIT - do climbs pass THROUGH bucket-adjacency (maxfr rises,
     then sheds = buckets are saddles/scaffolding) or go straight to
     entropy-typical territory (buckets are a disconnected attractor)?
  3. ESCAPE DYNAMICS - is the pure 70-bucket a strict local max under
     boundary-alignment flips? What do perturbed-bucket climbs do?

Cells (s=16, p=65537, accident-free):
  A: k=7, t=8  (delta=0.5, beyond Johnson; bucket 70, known max ~800)
     - 16 random pencil seeds + bucket-seeded runs (0..4 coords perturbed)
  B: k=8, t in {12, 11, 10, 9}  - the Johnson phase panel
     (Johnson agreement = 16*sqrt(0.5) = 11.31: t=12 below, t=11,10,9 beyond)

Output: trajectories.json
"""
import json
import math
import time

import numpy as np
import vanish


# ---------- helpers --------------------------------------------------------
def modinv(a, p):
    return pow(int(a) % p, p - 2, p)


def interp_full(xs, ys, dom, p):
    """Full eval vector of the degree-<k codeword through the k (x, y) pairs."""
    k = len(xs)
    w = []
    for j in range(k):
        d = 1
        for m in range(k):
            if m != j:
                d = d * ((xs[j] - xs[m]) % p) % p
        w.append(modinv(d, p))
    out = []
    for x in dom:
        if x in xs:
            out.append(ys[xs.index(x)])
            continue
        num = den = 0
        for j in range(k):
            tt = w[j] * modinv((x - xs[j]) % p, p) % p
            num = (num + tt * ys[j]) % p
            den = (den + tt) % p
        out.append(num * modinv(den, p) % p)
    return out


def pencil_seed(p, dom, k, petals, rng):
    """Sunflower seed: k-1 shared core coords + petal codewords on blocks
    (mirrors rs::cluster::random_pencil_seed)."""
    n = len(dom)
    idx = list(rng.permutation(n))
    core, pt = idx[: k - 1], idx[k - 1]
    cv = [int(rng.integers(0, p)) for _ in range(k - 1)]
    xs = [dom[i] for i in core] + [dom[pt]]
    pv = list({int(rng.integers(0, p)) for _ in range(petals * 3)})[:petals]
    cws = [interp_full(xs, cv + [y], dom, p) for y in pv]
    seed = [0] * n
    for i, c in enumerate(core):
        seed[c] = cv[i]
    fill = 0
    for z in range(n):
        if z in core:
            continue
        seed[z] = cws[fill % len(cws)][z]
        fill += 1
    return seed


def e1_stats(members, w, domv, p):
    """e_1 (sum of agreement-set points) distribution over the list."""
    L = len(members)
    if L == 0:
        return dict(e1H=0.0, maxfr=0.0, distinct=0)
    agree = members == w[None, :]  # L x n bool
    e1 = (agree @ domv) % p  # L
    _, counts = np.unique(e1, return_counts=True)
    fr = counts / L
    H = float(-(fr * np.log2(fr)).sum())
    return dict(e1H=round(H, 3), maxfr=round(float(counts.max()) / L, 4),
                distinct=int(len(counts)))


def greedy_traj(p, dom, k, t, seed_word, max_flips=500):
    """Greedy list-size climb (boundary-alignment flips, mirrors
    rs::cluster::optimize) recording full structure at every step."""
    n = len(dom)
    w = list(seed_word)
    relaxed = max(t - 1, k)
    domv = np.array(dom, dtype=np.int64)
    steps = []
    for _ in range(max_flips):
        pool = vanish.list_decode(p, dom, k, w, relaxed)
        P = np.array(pool, dtype=np.int64).reshape(len(pool), n)
        wv = np.array(w, dtype=np.int64)
        ag = (P == wv[None, :]).sum(axis=1)
        atT = P[ag >= t]
        steps.append(dict(L=int(len(atT)), **e1_stats(atT, wv, domv, p)))
        # boundary-alignment candidates: (coord, value) pairs from the pool.
        # For a flip w[x] <- v (v != w[x]):
        #   nl = |ag>=t+1| + |ag==t| - |ag==t & P[:,x]==w[x]| + |ag==t-1 & P[:,x]==v|
        # so per coordinate the best v is the mode of P[ag==t-1, x]:  O(n*L).
        best = None
        hi = int((ag >= t + 1).sum() + (ag == t).sum())
        rows_t, rows_b = P[ag == t], P[ag == t - 1]
        for x in range(n):
            base = hi - int((rows_t[:, x] == wv[x]).sum())
            if len(rows_b) == 0:
                continue
            col = rows_b[:, x]
            col = col[col != wv[x]]
            if len(col) == 0:
                continue
            vals, counts = np.unique(col, return_counts=True)
            j = int(counts.argmax())
            nl = base + int(counts[j])
            if best is None or nl > best[2]:
                best = (x, int(vals[j]), nl)
        if best is not None and best[2] > steps[-1]["L"]:
            w[best[0]] = best[1]
        else:
            break
    return w, steps


def run_cell(p, dom, k, t, seeds, tag, bucket=None, max_flips=500):
    out = []
    for kind, sw, sid in seeds:
        t0 = time.time()
        w, steps = greedy_traj(p, dom, k, t, sw, max_flips)
        out.append(dict(tag=tag, k=k, t=t, kind=kind, seed=sid,
                        steps=steps, final_L=steps[-1]["L"],
                        secs=round(time.time() - t0, 1)))
        print(f"  {tag} {kind}#{sid}: L {steps[0]['L']}->{steps[-1]['L']} "
              f"maxfr {steps[0]['maxfr']}->{steps[-1]['maxfr']} "
              f"({len(steps)} steps, {out[-1]['secs']}s)", flush=True)
    return out


if __name__ == "__main__":
    p, s = 65537, 16
    dom = list(vanish.subgroup(p, s))
    recs = []

    # ---- Cell A: k=7, t=8 (the well-mapped cell: bucket 70, max ~800) ----
    k, t = 7, 8
    petals = (s - k + 1) // (t - k + 1)
    seeds = [("pencil", pencil_seed(p, dom, k, petals,
                                    np.random.default_rng(i)), i)
             for i in range(16)]
    # bucket-seeded: pure x^8 word + 1..4 perturbed coords
    bw = [pow(x, 8, p) for x in dom]
    rng = np.random.default_rng(7)
    for npert in [0, 1, 2, 3, 4]:
        wpert = list(bw)
        for c in rng.choice(s, npert, replace=False):
            wpert[c] = int(rng.integers(0, p))
        seeds.append((f"bucket+{npert}", wpert, npert))
    recs += run_cell(p, dom, k, t, seeds, "A:k7t8")

    # ---- Cell B: phase panel k=8, t = 12(below J) / 11 / 10 / 9 ----------
    k = 8
    for t in [12, 11, 10, 9]:
        petals = max(1, (s - k + 1) // (t - k + 1))
        seeds = [("pencil", pencil_seed(p, dom, k, petals,
                                        np.random.default_rng(100 + i)), i)
                 for i in range(10)]
        recs += run_cell(p, dom, k, t, seeds, f"B:k8t{t}")

    meta = dict(p=p, s=s, johnson_agreement_k8=round(16 * math.sqrt(0.5), 2),
                bucket_A=int(vanish.m_struct(16, 8, 1)),
                buckets_B={t: int(vanish.m_struct(16, t, t - 8))
                           for t in [12, 11, 10, 9]})
    with open("trajectories.json", "w") as f:
        json.dump(dict(meta=meta, runs=recs), f)
    print("meta:", meta)
    print(f"wrote trajectories.json ({len(recs)} trajectories)")
