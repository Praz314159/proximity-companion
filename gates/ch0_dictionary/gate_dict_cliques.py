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

  M (mutation): a cut with one member deleted breaks the C1 ownership
     identity; a maximal clique enlarged by one index is no longer a
     clique of the cut (the C3 predicate rejects it).

Absorbs the clique-identity layer of suite s17 (zoo pins); the cloud-
fiber and accident layers of s17 belong to the ch. 1/2 passes.
Hardened standard (exhaustive work counters on both enumerations).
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
import sys as _s, os as _o
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
from _lib import dd

random.seed(3)

W18 = [14274, 45571, 60798, 30803, 16774, 53622, 23957, 63873,
       57198, 44950, 44028, 28126, 25267, 3166, 17634, 55356]
W14 = [1, 15, 66, 42, 79, 79, 29, 61, 94, 31, 9, 38, 52, 21, 32, 93]


def run_word(p, w, t, tag, pins=None):
    s, k = 16, 7
    r = k + 1
    dom = list(vanish.subgroup(p, s))
    idx = {x: i for i, x in enumerate(dom)}
    vs = vanish.VsSpace(p, s, k)

    cut = set()
    n_sub = 0
    for S in combinations(range(s), r):
        n_sub += 1
        if dd(p, [dom[i] for i in S], [w[i] for i in S]) == 0:
            cut.add(frozenset(S))
    assert n_sub == comb(s, r) == 12870, f"work counter: {tag} r-subsets"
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
    n_cand = 0
    cliques_m = []
    for T in combinations(range(s), m):
        n_cand += 1
        if all(frozenset(S) in cut for S in combinations(T, r)):
            cliques_m.append(T)
    assert n_cand == comb(s, m) == 11440, f"work counter: {tag} m-candidates"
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
    return {"cut": cut, "Ar": Ar, "At": At, "r": r}


def main():
    p = 65537
    top = list(map(int, vanish.top_word(p, 16, 8, 12)))
    run_word(p, top, 9, "p65537 top", pins={"Z": 810, "Lr": 810})
    run_word(p, W18, 9, "p65537 W18", pins={"Z": 404, "Lr": 188})
    art = run_word(97, W14, 9, "p97 W14")
    run_word(97, [random.randrange(97) for _ in range(16)], 9, "p97 rand")

    # M: mutation controls on the W14 artifacts
    cut, Ar, At, r = art["cut"], art["Ar"], art["At"], art["r"]
    assert len(cut) >= 1 and len(At) >= 1, "work counter: M artifacts"
    cut_bad = set(cut)
    cut_bad.discard(next(iter(cut)))
    own = sum(comb(len(A), r) for A in Ar)
    assert own != len(cut_bad), "M: cut with deleted member passes C1"
    A = max(At, key=len)
    x = next(i for i in range(16) if i not in A)
    A_bad = sorted(A | {x})
    assert not all(frozenset(S) in cut for S in combinations(A_bad, r)), \
        "M: enlarged agreement set still a clique of the cut"
    print("  M: mutation controls live (deleted cut member breaks C1; "
          "enlarged agreement set rejected as a clique)")
    print("gate_dict_cliques: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
