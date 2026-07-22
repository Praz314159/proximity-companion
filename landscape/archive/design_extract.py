"""Extract and canonicalize the extremal agreement hypergraph ("the design").

For an extremizer w with list {c_i}: edges A_i = {x : c_i(x) = w(x)} as index
sets over mu_16 in DISCRETE-LOG order (dom[i] = zeta^i). Certify the packing
property (|A_i| = t, |A_i ∩ A_j| <= k-1), compute invariants, canonicalize
under the realizability-preserving vertex group = dihedral D16 acting on
exponents (dilations i -> i+b, inversion i -> -i; Frobenius is trivial since
p = 1 mod 16), and compare:

    p=257 run A   vs   p=257 run B   (within-prime: same design?)
    p=257        vs   p=577          (across primes: field-universal object?)

Also: automorphism group of the design inside D16, link sizes (self-similarity),
intersection-size distribution, and the Johnson-chain upper bound for the
matching constant-weight code A(16,4,8) (edges = weight-8 words, pairwise
intersection <= 6 <=> Hamming distance >= 4).
"""
import json
from itertools import combinations

import numpy as np
import vanish
import trajectories as T

S, K, TT = 16, 7, 8


def find_extremizer(p, target, seeds):
    dom = list(vanish.subgroup(p, S))
    for sd in seeds:
        sw = T.pencil_seed(p, dom, K, 5, np.random.default_rng(sd))
        w, steps = T.greedy_traj(p, dom, K, TT, sw)
        if steps[-1]["L"] == target:
            return dom, w, sd
    raise RuntimeError(f"no seed in {seeds} reached {target} at p={p}")


def edges_of(p, dom, w):
    members = vanish.list_decode(p, dom, K, w, TT)
    P = np.array(members, dtype=np.int64)
    wv = np.array(w, dtype=np.int64)
    agree = P == wv[None, :]
    masks = []
    for row in agree:
        m = 0
        for i in range(S):
            if row[i]:
                m |= 1 << i
        masks.append(m)
    return sorted(masks)


def certify_packing(masks):
    assert all(bin(m).count("1") == TT for m in masks), "edge size != t"
    inter = {}
    for a, b in combinations(masks, 2):
        c = bin(a & b).count("1")
        assert c <= K - 1, "packing violated"
        inter[c] = inter.get(c, 0) + 1
    return inter


def dihedral_perms():
    perms = []
    for b in range(S):
        for sgn in (1, -1):
            perms.append([(sgn * i + b) % S for i in range(S)])
    return perms


def apply_perm(masks, perm):
    out = []
    for m in masks:
        nm = 0
        for i in range(S):
            if m >> i & 1:
                nm |= 1 << perm[i]
        out.append(nm)
    return sorted(out)


def canonical(masks):
    return min((tuple(apply_perm(masks, pi)) for pi in dihedral_perms()))


def invariants(masks):
    deg = [sum(m >> i & 1 for m in masks) for i in range(S)]
    inter = certify_packing(masks)
    return dict(edges=len(masks), degrees=sorted(deg),
                inter_dist={str(k): v for k, v in sorted(inter.items())})


def automorphisms(masks):
    ref = sorted(masks)
    return sum(1 for pi in dihedral_perms() if apply_perm(masks, pi) == ref)


def johnson_chain():
    # A(n,4,w) <= floor(n/w * A(n-1,4,w-1)); base A(n,4,2) = floor(n/2)
    a = 10 // 2                      # A(10,4,2)
    chain = {(10, 2): a}
    for n, w in [(11, 3), (12, 4), (13, 5), (14, 6), (15, 7), (16, 8)]:
        a = n * a // w
        chain[(n, w)] = a
    return chain


if __name__ == "__main__":
    print("finding exact-810 extremizers ...")
    domA, wA, sdA = find_extremizer(257, 810, range(10))
    domB, wB, sdB = find_extremizer(257, 810, range(sdA + 1, 40))
    domC, wC, sdC = find_extremizer(577, 810, range(10))
    print(f"  p=257 seeds {sdA},{sdB}; p=577 seed {sdC}")

    H = {}
    for name, (dom, w, p) in dict(A=(domA, wA, 257), B=(domB, wB, 257),
                                  C=(domC, wC, 577)).items():
        masks = edges_of(p, dom, w)
        inv = invariants(masks)
        H[name] = dict(p=p, masks=masks, inv=inv, canon=canonical(masks))
        print(f"run {name} (p={p}): edges={inv['edges']} "
              f"degrees[min,max]=[{min(inv['degrees'])},{max(inv['degrees'])}] "
              f"packing CERTIFIED; intersection dist {inv['inter_dist']}; "
              f"|Aut ∩ D16| = {automorphisms(masks)}")

    same_AB = H["A"]["canon"] == H["B"]["canon"]
    same_AC = H["A"]["canon"] == H["C"]["canon"]
    inv_AB = H["A"]["inv"] == H["B"]["inv"]
    inv_AC = H["A"]["inv"] == H["C"]["inv"]
    print(f"\nwithin-prime  (257a vs 257b): invariants "
          f"{'EQUAL' if inv_AB else 'DIFFER'}; dihedral-canonical "
          f"{'IDENTICAL' if same_AB else 'DISTINCT'}")
    print(f"across primes (257  vs 577 ): invariants "
          f"{'EQUAL' if inv_AC else 'DIFFER'}; dihedral-canonical "
          f"{'IDENTICAL' if same_AC else 'DISTINCT'}")

    # self-similarity: link sizes (edges through each vertex)
    for name in ("A", "C"):
        deg = H[name]["inv"]["degrees"]
        print(f"link sizes run {name}: {sorted(set(deg))} (K(15,6,7) = 405)")

    chain = johnson_chain()
    print("\nconstant-weight-code comparison (edges = CW code n=16 d=4 w=8):")
    print(f"  Johnson-chain upper bound A(16,4,8) <= {chain[(16, 8)]}")
    print(f"  measured design D(16,7,8) = 810; classical RS bound = 1430")
    print(f"  chain values: {[(k, v) for k, v in chain.items()]}")
    print("  (exact A(16,4,8) from Brouwer tables: pending lookup)")

    with open("design_extract.json", "w") as f:
        json.dump({n: dict(p=h["p"], masks=h["masks"], inv=h["inv"])
                   for n, h in H.items()}, f)
    print("wrote design_extract.json")
