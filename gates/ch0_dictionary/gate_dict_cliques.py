#!/usr/bin/env python3
r"""Gate: ownership and the clique identity (streamlined notes v2,
ch. 0: dict:ownership, dict:cliques).

On words with populated lists at (16,7) -- the theorem top word
(|Z| = 810, every member at agreement exactly 8), the pinned 18-word
(|Z| = 404, Lambda_8 = 188), and the p = 97 extremal:

  C1 (dict:ownership, rung): |Z(b)| = sum over Lambda_r of C(a_f, r),
     with the cut enumerated by divided differences and cross-checked
     against vanish.VsSpace.strata_counts;
  C2 (dict:ownership, depth): the m-clique count of Z(b) equals
     sum over Lambda_m of C(a_f, m), with m-cliques enumerated
     DIRECTLY (every r-subset inside the candidate is tested);
  C3 (dict:cliques): f -> A_f is a bijection from Lambda_t onto the
     maximal cliques of size >= t: the enumerated maximal cliques
     equal the decoded agreement sets exactly.

Absorbs the clique-identity layer of suite s17 (zoo pins); the cloud-
fiber and accident layers of s17 belong to the ch. 1/2 passes.
"""

GATE = {
    "labels": ["dict:ownership", "dict:cliques", "dict:list"],
    "notes": "v2 ch.0 (cliques of the cut)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": ["vanish.list_decode", "vanish.VsSpace"],
    "supersedes": ["suite/s17_zoo_families.py (clique layer)"],
    "regenerate": "python3 gates/ch0_dictionary/gate_dict_cliques.py",
}

import random
import sys
from itertools import combinations
from math import comb

import vanish

random.seed(3)

W18 = [14274, 45571, 60798, 30803, 16774, 53622, 23957, 63873,
       57198, 44950, 44028, 28126, 25267, 3166, 17634, 55356]
W14 = [1, 15, 66, 42, 79, 79, 29, 61, 94, 31, 9, 38, 52, 21, 32, 93]


def dd(p, xs, ys):
    acc = 0
    for i, xi in enumerate(xs):
        den = 1
        for j, xj in enumerate(xs):
            if j != i:
                den = den * ((xi - xj) % p) % p
        acc = (acc + ys[i] * pow(den, p - 2, p)) % p
    return acc


def run_word(p, w, t, tag, pins=None):
    s, k = 16, 7
    r = k + 1
    dom = list(vanish.subgroup(p, s))
    idx = {x: i for i, x in enumerate(dom)}
    vs = vanish.VsSpace(p, s, k)

    cut = set()
    for S in combinations(range(s), r):
        if dd(p, [dom[i] for i in S], [w[i] for i in S]) == 0:
            cut.add(frozenset(S))
    strata = list(vs.strata_counts(vs.syndrome(w)))
    assert sum(strata) == len(cut), f"{tag}: strata sum vs cut"

    def members(m):
        out = []
        for f in vanish.list_decode(p, dom, k, w, m):
            f = list(map(int, f))
            A = frozenset(i for i in range(s) if f[i] == w[i])
            out.append(A)
        return out

    # C1: rung ownership
    Ar = members(r)
    own = sum(comb(len(A), r) for A in Ar)
    assert own == len(cut), f"{tag}: C1 rung ownership {own} != {len(cut)}"
    if pins:
        assert len(cut) == pins["Z"], f"{tag}: |Z| pin"
        assert len(Ar) == pins["Lr"], f"{tag}: Lambda_r pin"

    # C2: depth ownership at m = r+1 by direct clique enumeration
    m = r + 1
    cliques_m = [T for T in combinations(range(s), m)
                 if all(frozenset(S) in cut for S in combinations(T, r))]
    Am = members(m)
    assert len(cliques_m) == sum(comb(len(A), m) for A in Am), \
        f"{tag}: C2 depth ownership at m={m}"

    # C3: maximal cliques of size >= t == decoded agreement sets
    At = members(t)
    maximal = set()
    for T in cliques_m:                       # size t = r+1 candidates
        Tset = set(T)
        ext = False
        for x in range(s):
            if x in Tset:
                continue
            T2 = Tset | {x}
            if all(frozenset(S) in cut for S in combinations(sorted(T2), r)):
                ext = True
                break
        if not ext:
            maximal.add(frozenset(T))
    # size t+1 cliques are automatically maximal here (t+1 = 10, no
    # 11-cliques at these words -- assert that)
    bigger = [T for T in combinations(range(s), m + 1)
              if all(frozenset(S) in cut for S in combinations(T, r))]
    for T in bigger:
        maximal.add(frozenset(T))
    huge = [T for T in combinations(range(s), m + 2)
            if all(frozenset(S) in cut for S in combinations(T, r))]
    assert not huge, f"{tag}: unexpected {m+2}-cliques"
    assert maximal == set(At), f"{tag}: C3 maximal-clique bijection"
    print(f"  {tag}: |Z|={len(cut)} strata={strata} |Lam_{r}|={len(Ar)} "
          f"{m}-cliques={len(cliques_m)} maximal>={t}: {len(maximal)} "
          f"== |Lam_{t}|={len(At)}")


def main():
    p = 65537
    top = list(map(int, vanish.top_word(p, 16, 8, 12)))
    run_word(p, top, 9, "p65537 top", pins={"Z": 810, "Lr": 810})
    run_word(p, W18, 9, "p65537 W18", pins={"Z": 404, "Lr": 188})
    run_word(97, W14, 9, "p97 W14")
    run_word(97, [random.randrange(97) for _ in range(16)], 9, "p97 rand")
    print("gate_dict_cliques: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
