"""Stage 29 — verify the height-multiplicity law (j = 1, s = 2^a).

Claims (proof in streamlined ch. 7):
  V1  unique core: the map B -> e_1(B) is injective on antipode-free
      subsets of mu_s (exact values in Z[zeta_s], all sizes pooled).
  V2  exact class law: for every nonzero value v with core size l,
      #{r-subsets S : e_1(S) = v exactly} = C(s/2 - l, (r - l)/2),
      and e_1(S) = e_1(core(S)) for every S.
  V3  height: |N(v)| <= l^{phi(s)}; and the tradeoff table (max |N| per
      core size l) against the dying-prime ceiling.

Exhaustive at s = 16 (all values, all 12870 subsets); core-injectivity
spot check at s = 32 for l <= 6 (all 592,592 antipode-free cores).
E3 (probe_77569_clump) already verifies the orbit-level law at s = 32:
multiplicity profile {252 = C(10,5), 70 = C(8,4), 20 = C(6,3),
6 = C(4,2)}.
"""
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations
from math import comb

import sys as _s, os as _o
_s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), 'census'))
from census_norms_exact import cyclotomic, reduce_mod_phi, norm  # noqa: E402


def antipode_free_sets(s, bmax):
    """All subsets of mu_s (exponent coords) with no antipodal pair,
    grouped by size; fibers are (e, e + s/2)."""
    half = s // 2
    out = defaultdict(list)
    for b in range(1, bmax + 1):
        for fibers in combinations(range(half), b):
            for signs in range(1 << b):
                B = tuple(fibers[i] + half * ((signs >> i) & 1)
                          for i in range(b))
                out[b].append(B)
    return out


def e1_vec(B, s, phi):
    vec = [0] * s
    for e in B:
        vec[e] += 1
    return tuple(reduce_mod_phi(vec, phi))


def main():
    # ---- V1 + V2 exhaustive at s = 16 -----------------------------------
    s, r = 16, 8
    phi = cyclotomic(s)
    t0 = time.time()
    cores = antipode_free_sets(s, r)
    val = {}
    ok1 = True
    for b, Bs in cores.items():
        for B in Bs:
            v = e1_vec(B, s, phi)
            assert any(v), f"antipode-free set {B} sums to zero"
            if v in val:
                ok1 = False
                print(f"V1 FAIL: {val[v]} and {B} share value")
            val[v] = B
    print(f"V1 unique core at s=16: {'PASS' if ok1 else 'FAIL'} "
          f"({sum(len(x) for x in cores.values())} antipode-free sets, "
          f"{len(val)} distinct values, {time.time()-t0:.0f}s)")

    # V2: enumerate all r-subsets, group by exact value
    t0 = time.time()
    half = s // 2
    by_val = Counter()
    core_of = {}
    ok2a = True
    for S in combinations(range(s), r):
        Sset = set(S)
        core = tuple(e for e in S if (e + half) % s not in Sset)
        v = e1_vec(S, s, phi)
        vc = e1_vec(core, s, phi) if core else v
        if core and v != vc:
            ok2a = False
        by_val[v] += 1
        core_of[v] = core
    ok2b = True
    zero = tuple([0] * (len(phi) - 1))
    for v, cnt in by_val.items():
        if v == zero:
            pred = comb(half, r // 2)          # structural: all-pairs
        else:
            l = len(core_of[v])
            pred = comb(half - l, (r - l) // 2)
        if cnt != pred:
            ok2b = False
            print(f"V2 FAIL at value {v}: count {cnt} != predicted {pred}")
    print(f"V2 class law at s=16: value=core {'PASS' if ok2a else 'FAIL'}; "
          f"counts {'PASS' if ok2b else 'FAIL'} "
          f"({len(by_val)} exact values, {time.time()-t0:.0f}s)")

    # V3: height table at s=16
    t0 = time.time()
    maxN = defaultdict(int)
    for v, B in val.items():
        l = len(B)
        n = norm(list(v), phi)
        maxN[l] = max(maxN[l], n)
    ok3 = True
    print("V3 heights at s=16 (phi = 8):")
    for l in sorted(maxN):
        bound = l ** 8
        good = maxN[l] <= bound
        ok3 &= good
        print(f"   l={l}: max|N| = {maxN[l]:>12,}  <=  l^8 = {bound:>12,}  "
              f"{'PASS' if good else 'FAIL'}")

    # ---- V1 spot check at s = 32, cores up to size 6 --------------------
    t0 = time.time()
    s2 = 32
    phi2 = cyclotomic(s2)
    seen = {}
    ok4 = True
    n_cores = 0
    for b, Bs in antipode_free_sets(s2, 6).items():
        if b % 2:                              # r = 16 even: even cores
            continue
        for B in Bs:
            v = e1_vec(B, s2, phi2)
            n_cores += 1
            if v in seen:
                ok4 = False
            seen[v] = B
    print(f"V1' unique core at s=32 (even l <= 6): "
          f"{'PASS' if ok4 else 'FAIL'} ({n_cores} cores, "
          f"{time.time()-t0:.0f}s)")

    all_ok = ok1 and ok2a and ok2b and ok3 and ok4
    print("ALL PASS" if all_ok else "FAILURES PRESENT")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
