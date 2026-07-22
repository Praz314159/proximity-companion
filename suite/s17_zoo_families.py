"""s17 — the syndrome-family zoo pins (moment cloud + decode + cliques).

Pins the q=1 family landscape of the hyperplane zoo:
  cloud fibers at (16,8): top class 810, additive zero-fiber 70, e_4
  zero-fiber 266 (clean primes); accident jumps at p=97 (additive 198,
  e_4 298) with the top class immune (810); decode: top word -> L=810 all
  at agreement exactly 8; e_4 word x^11 -> 266; the clique identity
  |Z| = sum C(a_f, 8) on the ratio family (698 = 203 + C(12,8)).
"""
import sys
from collections import Counter
from math import comb

import numpy as np
import vanish
from common import report


def main():
    checks = []
    for p, add_fib, e4_fib in ((65537, 70, 266), (97, 198, 298)):
        dom = vanish.subgroup(p, 16)
        V = vanish.moment_cloud(p, dom, 8)
        top = max(Counter(V[:, 8].tolist()).values())
        add = int((V[:, 1] == 0).sum())
        e4 = int((V[:, 4] == 0).sum())
        checks.append((f"p={p}: top class 810 / e1-fiber {add_fib} / e4-fiber {e4_fib}",
                       (top, add, e4) == (810, add_fib, e4_fib),
                       f"got {(top, add, e4)}"))
    p = 65537
    dom = list(vanish.subgroup(p, 16))
    w = vanish.top_word(p, 16, 8, 4)
    m = vanish.list_decode(p, dom, 7, list(w), 8)
    agree = (m.astype(np.int64) == np.array(w, dtype=np.int64)[None, :]).sum(axis=1)
    checks.append(("top word: L=810, all agreement exactly 8",
                   len(m) == 810 and set(agree.tolist()) == {8}, f"L={len(m)}"))
    w4 = vanish.word_from_syndrome(p, dom, 8, [0, 0, 0, 0, 1, 0, 0, 0, 0])
    checks.append(("e4 family word x^11: L=266",
                   len(vanish.list_decode(p, dom, 7, list(w4), 8)) == 266, ""))
    # ratio family + clique identity
    V = vanish.moment_cloud(p, dom, 8).astype(np.int64)
    e2, e6 = V[:, 2], V[:, 6]
    nz = e2 != 0
    inv2 = np.array([int(x) for x in vanish.inv_mod([int(x) for x in e2[nz]], p)])
    rho = Counter(((e6[nz] * inv2) % p).tolist()).most_common(1)[0][0]
    b = [0, 0, (-rho) % p, 0, 0, 0, 1, 0, 0]
    cut = int(vanish.cut_counts(p, dom, 8, [b])[0])
    wr = vanish.word_from_syndrome(p, dom, 8, b)
    mr = vanish.list_decode(p, dom, 7, list(wr), 8)
    agree = (mr.astype(np.int64) == np.array(wr, dtype=np.int64)[None, :]).sum(axis=1)
    clique = sum(comb(int(a), 8) for a in agree)
    checks.append(("ratio family: cut 698 = clique identity, L=204",
                   cut == 698 and clique == cut and len(mr) == 204,
                   f"cut={cut} clique={clique} L={len(mr)}"))
    return report("s17_zoo_families", checks)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
