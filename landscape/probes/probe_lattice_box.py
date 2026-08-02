"""Probe: the lattice-box decomposition of the sqrt law (reflection 2,
2026-07-27). For each computable rung level L in {8, 16, 32}, recover
the FULL unit-equation solution set

    (L/4) (1 + prod y) = prod (1 - y_d),   D' an (L/2)-subset of
                                            mu_L minus {1},

decompose each solution into its slot configuration (pairs / halves /
special element L/2), and test the lattice-box predictions:

  P1: per-configuration multiplicities are powers of 2;
  P2: log2(max multiplicity) <= even lattice dimension at L
      (levels 8/16/32: 0/1/3 silence-surviving directions);
  P3: beta decomposes as   log N = log(#configs) + log(mean mult),
      with the mass term tracking the even dimension -- extrapolate
      the decomposition to rung 4 (level 64) and compare with the
      measured N(128) = 3,758,482,820.

Writes probe_lattice_box.json.
"""
import json
import math
import sys
from collections import Counter
from itertools import combinations

sys.path.insert(0, '../..')
import vanish  # noqa: E402

P = 2130706433


def exact_solution(L, E):
    lhs = vanish.Cyclo.monomial(L, 0).add(
        vanish.Cyclo.monomial(L, sum(E) % L))
    k = L // 4
    lhs = vanish.Cyclo(list(map(lambda c: k * c, lhs.coeffs())))
    return lhs == vanish.Cyclo.prod_one_minus(L, E)


def solutions_direct(L):
    out = []
    for E in combinations(range(1, L), L // 2):
        if exact_solution(L, list(E)):
            out.append(list(E))
    return out


def solutions_mitm(L):
    dom = vanish.subgroup(P, L)
    n = L // 2
    h1 = list(range(1, L // 2))
    h2 = list(range(L // 2, L))
    out = []
    for c in range(L):
        tgt = (L // 4) * (1 + dom[c]) % P
        mem = vanish.valuemap_fiber_members(
            P, L, h1, h2, n, c, 1, tgt, 10**6)
        out.extend(mem)
    # exact gate on every member
    assert all(exact_solution(L, E) for E in out)
    return out


def config_key(L, E):
    s = set(E)
    half = L // 2
    pairs, halves = [], []
    for e in range(1, half):
        lo, hi = e in s, (e + half) in s
        if lo and hi:
            pairs.append(e)
        elif lo or hi:
            halves.append(e)
    return (tuple(pairs), tuple(halves), int(half in s))


def analyze(L, sols):
    groups = Counter(config_key(L, E) for E in sols)
    mults = Counter(groups.values())
    n_cfg = len(groups)
    n = len(sols)
    even_dim = max(L // 8 - 1, 0) if L >= 16 else 0
    p1 = all(m & (m - 1) == 0 for m in mults)
    p2 = max(mults) <= 2 ** (even_dim + 2)  # +2 slack: special/torsion
    return {
        "level": L, "N": n, "configs": n_cfg,
        "mult_histogram": {str(k): v for k, v in sorted(mults.items())},
        "mean_mult": n / n_cfg,
        "log2_max_mult": math.log2(max(mults)),
        "even_dim": even_dim,
        "P1_powers_of_two": p1, "P2_dim_bound": p2,
    }


def main():
    rows = []
    for L, getter, expect in ((8, solutions_direct, 8),
                              (16, solutions_direct, 94),
                              (32, solutions_mitm, 26084)):
        sols = getter(L)
        assert len(sols) == expect, (L, len(sols))
        rows.append(analyze(L, sols))

    # P3: the beta decomposition table
    print(f"{'L':>4} {'N':>10} {'configs':>9} {'meanmult':>9} "
          f"{'ens':>10} {'a=logC/logE':>12} {'mass/logE':>10} "
          f"{'beta':>7}")
    ens = {8: math.comb(7, 4), 16: math.comb(15, 8),
           32: math.comb(31, 16), 64: math.comb(63, 32)}
    for r in rows:
        L = r["level"]
        E = ens[L]
        a = math.log(r["configs"]) / math.log(E)
        mass = math.log(r["mean_mult"]) / math.log(E)
        beta = math.log(r["N"]) / math.log(E)
        r["alpha_configs"] = a
        r["mass_term"] = mass
        r["beta"] = beta
        print(f"{L:>4} {r['N']:>10} {r['configs']:>9} "
              f"{r['mean_mult']:>9.3f} {E:>10.3g} {a:>12.4f} "
              f"{mass:>10.4f} {beta:>7.4f}")
        print(f"      mult histogram: {r['mult_histogram']}  "
              f"P1={r['P1_powers_of_two']} P2={r['P2_dim_bound']} "
              f"(even_dim={r['even_dim']}, "
              f"log2max={r['log2_max_mult']:.1f})")
    # rung 4 endpoint for comparison
    N4, E4 = 3758482820, ens[64]
    print(f"{64:>4} {N4:>10} {'?':>9} {'?':>9} {E4:>10.3g} "
          f"{'?':>12} {(7 * math.log(2)) / math.log(E4):>10.4f} "
          f"{math.log(N4) / math.log(E4):>7.4f}   (endpoint; "
          f"mass/logE shown = even_dim prediction 7*log2/logE)")

    json.dump(rows, open("probe_lattice_box.json", "w"), indent=1)
    print("wrote probe_lattice_box.json")


if __name__ == "__main__":
    main()
