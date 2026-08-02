"""Parity gate: the numpy reference mirror (analysis/toolkit.py)
against the primary rust engine (vanish). Run after any change to
either side. ALL PASS = the mirror is faithful.
"""
import cmath
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))  # empirics/ on path -> analysis package
import vanish  # noqa: E402
from analysis.toolkit import (  # noqa: E402
    e_vector_exact, foldunit_matrix, half_tables, fiber_counts,
    negamul, one_minus, prod_one_minus_is)

P = 2130706433


def check_ring_ops():
    ok = True
    # product parity on the hand census + a spread of subsets
    cases = [(8, [1, 3, 5, 7]), (8, [2, 3, 5, 6]), (8, [1, 2, 6, 7]),
             (32, [1, 2, 3, 5, 8, 13, 21, 30]),
             (32, list(range(1, 16)) + [17])]
    for s, exps in cases:
        half = s // 2
        acc = [1] + [0] * (half - 1)
        for e in exps:
            acc = negamul(acc, one_minus(e % s, half), half)
        ok &= acc == vanish.Cyclo.prod_one_minus(s, exps).coeffs()
    # eq_int parity
    ok &= prod_one_minus_is([1, 3, 5, 7], 4, 2) \
        == vanish.Cyclo.prod_one_minus(8, [1, 3, 5, 7]).eq_int(2)
    # e-vector parity
    es_py = e_vector_exact([1, 3, 5, 7], 8, 4)
    es_rs = vanish.Cyclo.e_vector(16, [1, 3, 5, 7], 4)
    ok &= all(a == b.coeffs() for a, b in zip(es_py, es_rs))
    return ok


def check_census():
    dom = vanish.subgroup(P, 32)
    g1 = half_tables(dom, list(range(1, 16)), P, 32)
    g2 = half_tables(dom, list(range(17, 32)), P, 32)
    pp = np.uint64(P)
    chunks = []
    for (j, s_), (a, _) in g1.items():
        got = g2.get((16 - j, (-s_) % 32))
        if got is None:
            continue
        chunks.append(((a[:, None] * got[0][None, :]) % pp).ravel())
    counts, uniq = fiber_counts(np.concatenate(chunks))
    i = counts.argmax()
    py = (int(counts.sum()), len(uniq), int(counts[i]), int(uniq[i]),
          int((counts.astype(object) ** 2).sum()))
    rs = vanish.valuemap_census(
        P, 32, list(range(1, 16)), list(range(17, 32)), 16, 0, 1)
    return py == tuple(rs)


def check_fold_units():
    ok = True
    z = cmath.exp(2j * cmath.pi / 32)
    for e in range(1, 16):
        if e == 8:
            continue
        c = vanish.fold_unit(32, e).coeffs()
        val = sum(ci * z ** i for i, ci in enumerate(c))
        ok &= abs(math.log(abs(val))
                  - math.log(abs(1 / math.tan(math.pi * e / 32)))) < 1e-9
    lo, hi, independent = vanish.foldunit_rank_certificate(32)
    sv = np.linalg.svd(foldunit_matrix(32), compute_uv=False)
    ok &= independent and sv.min() > 1.0
    return ok


def main():
    checks = [
        ("exact ring ops: toolkit mirror == vanish.Cyclo", check_ring_ops()),
        ("shell census: toolkit half tables == vanish.valuemap "
         "(total/distinct/max/argmax/second moment)", check_census()),
        ("fold units: closed form matches i*cot embedding; certified "
         "rank consistent with the float lattice", check_fold_units()),
    ]
    fails = 0
    for name, okc in checks:
        print(f"[{'PASS' if okc else 'FAIL'}] {name}")
        fails += not okc
    print("ALL PASS" if not fails else f"{fails} FAILURES")
    return fails


if __name__ == "__main__":
    sys.exit(main())
