"""Family map — step 1 for the spiked-top-word family at (32, 15, 17).

Family (mu0 normalized to 1):

    w(c, a, aa, ab) = x^15 + zeta_32^c x^31 + aa delta_a + ab delta_{a+16}

Known points (stage 31): 2423 = (c=2, a=14, equal weights), 2202 twice
at a=7 (c=12 and c=30, generic weights). Two phases:

  --phase anatomy  (GPU 0): weight-plane structure at the 3 known
      cells — scale line m*(aa,ab), ratio line (aa, t*ab), equal line
      (m, m), 64 random pairs. Plateau vs curve vs point.
  --phase cells    (GPU 1): all 512 (c, a) cells x 5 transplanted
      weight vectors [s53, s53 swapped, s71, s71 swapped, eq-lambda*],
      then the 3 x 32 exact dilation-covariant orbits (must reproduce
      L identically — internal consistency check).

Each phase re-dissects the archived words (position-space solve) and
gates on L = [2423, 2202, 2202] before sweeping.
"""
import argparse
import json
import random
import sys

sys.path.insert(0, "/workspace")
from decode_gpu import gpu_list_size  # noqa: E402

import vanish  # noqa: E402

P = 2130706433
S, K, T = 32, 15, 17
WORDS = [
    ("/workspace/word_L2423_s114.json", 2423),
    ("/workspace/out/word_L2202_s53.json", 2202),
    ("/workspace/out/word_L2202_s71.json", 2202),
]

vs32 = vanish.VsSpace(P, S, K)
DOM = vs32.domain()


def dissect(w):
    """-> (a, cls, aa, ab): family coordinates, mu0-normalized."""
    p, n = P, S
    ninv = pow(n, p - 2, p)
    wt = vs32.word(vs32.syndrome(w))
    c = []
    for j in range(n):
        acc = 0
        for i, v in enumerate(wt):
            acc = (acc + v * pow(DOM[i], (n - j) % n, p)) % p
        c.append(acc * ninv % p)
    for a in range(16):
        xai = pow(DOM[a], p - 2, p)
        xbi = pow(DOM[a + 16], p - 2, p)
        A = [[pow(xai, j, p), pow(xbi, j, p)] for j in (16, 17)]
        det = (A[0][0] * A[1][1] - A[0][1] * A[1][0]) % p
        if det == 0:
            continue
        dinv = pow(det, p - 2, p)
        t0, t1 = c[16] * n % p, c[17] * n % p
        la = (t0 * A[1][1] - t1 * A[0][1]) * dinv % p
        lb = (A[0][0] * t1 - A[1][0] * t0) * dinv % p
        if all((la * pow(xai, j, p) + lb * pow(xbi, j, p)) % p
               == c[j] * n % p for j in range(16, 31)):
            mu0 = (c[15] - ninv * (la * pow(xai, 15, p)
                                   + lb * pow(xbi, 15, p))) % p
            mu16 = (c[31] - ninv * (la * pow(xai, 31, p)
                                    + lb * pow(xbi, 31, p))) % p
            ratio = mu16 * pow(mu0, p - 2, p) % p
            cls = DOM.index(ratio)
            m0i = pow(mu0, p - 2, p)
            return a, cls, la * m0i % p, lb * m0i % p
    raise SystemExit("dissection failed")


def family_word(cls, a, aa, ab):
    w = [(pow(x, 15, P) + DOM[cls] * pow(x, 31, P)) % P for x in DOM]
    w[a] = (w[a] + aa) % P
    w[a + 16] = (w[a + 16] + ab) % P
    return w


def decode(w):
    L = gpu_list_size(P, DOM, w, K, T)
    return int(L[0] if isinstance(L, tuple) else L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["anatomy", "cells"])
    args = ap.parse_args()

    known = []
    for path, expect in WORDS:
        W = json.load(open(path))
        a, cls, aa, ab = dissect(W["w"])
        Lg = decode(family_word(cls, a, aa, ab))
        print(f"GATE {path.split('/')[-1]}: cell (c={cls}, a={a}) "
              f"L={Lg} (expect {expect})", flush=True)
        assert Lg == expect
        known.append((path.split("/")[-1].split(".")[0], cls, a, aa, ab))

    inv = lambda x: pow(x, P - 2, P)  # noqa: E731
    rng = random.Random(9)
    results = {}

    if args.phase == "anatomy":
        ms = ([m for m in range(1, 9)] + [P - 1, P - 2, inv(2), inv(4)]
              + [DOM[1], DOM[2], DOM[3], DOM[4], DOM[8]]
              + [rng.randrange(1, P) for _ in range(7)])
        for tag, cls, a, aa, ab in known:
            for m in ms:
                L = decode(family_word(cls, a, m * aa % P, m * ab % P))
                results[f"{tag}|scale|{m}"] = L
                if L:
                    print(f"{tag} scale m={m} L={L}", flush=True)
            ts = ([1, P - 1, 2, inv(2), DOM[1], DOM[3], aa * inv(ab) % P]
                  + [rng.randrange(1, P) for _ in range(9)])
            for t in ts:
                L = decode(family_word(cls, a, aa, t * ab % P))
                results[f"{tag}|ratio|{t}"] = L
                if L:
                    print(f"{tag} ratio t={t} L={L}", flush=True)
            for m in ms[:16]:
                L = decode(family_word(cls, a, m, m))
                results[f"{tag}|equal|{m}"] = L
                if L:
                    print(f"{tag} equal m={m} L={L}", flush=True)
            for i in range(64):
                ra, rb = rng.randrange(1, P), rng.randrange(1, P)
                L = decode(family_word(cls, a, ra, rb))
                results[f"{tag}|rand|{ra},{rb}"] = L
                if L:
                    print(f"{tag} rand ({ra},{rb}) L={L}", flush=True)
            print(f"{tag} anatomy done", flush=True)
        out = "/workspace/out/familymap_anatomy.json"

    else:
        vecs = [(k[0], k[3], k[4]) for k in known]
        vecs += [(k[0] + "-swap", k[4], k[3]) for k in known[1:]]
        for cls in range(32):
            hits = []
            for a in range(16):
                for tag, aa, ab in vecs:
                    L = decode(family_word(cls, a, aa, ab))
                    results[f"c{cls}|a{a}|{tag}"] = L
                    if L:
                        hits.append((a, tag, L))
            print(f"class {cls}: hits {hits}", flush=True)
        # dilation-covariant orbit check: exact L reproduction expected
        for tag, cls, a, aa, ab in known:
            zi15 = [pow(inv(DOM[d]), 15, P) for d in range(32)]
            bad = 0
            for d in range(32):
                c2 = (cls + 16 * d) % 32
                pos = (a - d) % 32
                a2, sw = (pos, False) if pos < 16 else (pos - 16, True)
                na, nb = (aa * zi15[d] % P, ab * zi15[d] % P)
                if sw:
                    na, nb = nb, na
                L = decode(family_word(c2, a2, na, nb))
                results[f"orbit|{tag}|d{d}"] = L
                if L != {"word_L2423_s114": 2423}.get(tag, 2202):
                    bad += 1
                    print(f"ORBIT MISMATCH {tag} d={d}: L={L}", flush=True)
            print(f"orbit {tag}: {32 - bad}/32 exact", flush=True)
        out = "/workspace/out/familymap_cells.json"

    json.dump({"p": P, "phase": args.phase, "results": results}, open(out, "w"))
    print(f"FAMILYMAP-{args.phase.upper()}-DONE", flush=True)


if __name__ == "__main__":
    main()
