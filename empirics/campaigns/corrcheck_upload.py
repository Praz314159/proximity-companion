"""Correlation check on the ratio line (the pointwise-bad line).

Line: w(z) = top_30 + aa*delta_7 + z*delta_23  (s71's cell, lambda_a
tuned; anatomy showed L(z) = 972 for every random z, 2202 at the sink).

Theory: q in list(w(z1)) and list(w(z2)) for z1 != z2 implies q has
>= 17 agreements avoiding position 23, hence q is in EVERY list on the
line ("persistent core"). So |list(z1) ^ list(z2)| == |list(z)| == 972
for random z would mean the lists are literally identical — the line is
pointwise-bad but fully CORRELATED (constant codeword explains every
point; correlated agreement holds; NOT an attack). Any deficit in the
intersection = genuinely uncorrelated mass.
"""
import json
import math
import sys

import numpy as np

sys.path.insert(0, "/workspace")
import cupy as cp  # noqa: E402
import decode_gpu as dg  # noqa: E402
import familymap as fm  # noqa: E402

P, K, T = fm.P, fm.K, fm.T
DOM = fm.DOM


def list_fingerprints(word, cap=1 << 26, tile=1 << 26):
    """gpu_list_size fast path, returning the set of distinct rows."""
    n = len(DOM)
    total = math.comb(n, K)
    dom_d = cp.asarray(DOM, dtype=cp.uint32)
    word_d = cp.asarray(word, dtype=cp.uint32)
    inv_d, binom_d = dg._tables(P, DOM, K)
    minv = dg.barrett_minv(P)
    out_ids = cp.zeros(cap * K, dtype=cp.uint32)
    out_count = cp.zeros(1, dtype=cp.int32)
    threads = 256
    for base in range(0, total, tile):
        span = min(tile, total - base)
        blocks = (span + threads - 1) // threads
        dg._mod_tmpl(n, K)((blocks,), (threads,),
                           (np.int32(T), np.uint32(P), minv,
                            dom_d, word_d, inv_d, binom_d,
                            np.int64(total), np.int64(base),
                            out_ids, out_count, np.int32(cap)))
    cp.cuda.Stream.null.synchronize()
    hits = int(out_count[0])
    assert hits <= cap
    ids = np.unique(cp.asnumpy(out_ids[: hits * K]).reshape(hits, K), axis=0)
    return set(map(tuple, ids))


W71 = json.load(open("/workspace/out/word_L2202_s71.json"))
a, cls, aa, ab = fm.dissect(W71["w"])
print(f"cell (c={cls}, a={a}); sink z = ab", flush=True)

zs = [("sink", ab), ("rand1", 123456789), ("rand2", 987654321),
      ("rand3", 55555555), ("zero", 0)]
fps = {}
for tag, z in zs:
    w = fm.family_word(cls, a, aa, z)
    fps[tag] = list_fingerprints(w)
    print(f"z={tag}: |list| = {len(fps[tag])}", flush=True)

tags = [t for t, _ in zs]
for i in range(len(tags)):
    for j in range(i + 1, len(tags)):
        inter = len(fps[tags[i]] & fps[tags[j]])
        print(f"|{tags[i]} ^ {tags[j]}| = {inter}", flush=True)

core = set.intersection(*(fps[t] for t in ("rand1", "rand2", "rand3")))
print(f"persistent core (3 random z) = {len(core)}; "
      f"core within sink: {len(core & fps['sink'])}", flush=True)
print("CORRCHECK-DONE", flush=True)
