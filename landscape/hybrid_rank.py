"""Hybrid rank tests — the q=2 mechanism hunt.

A frozen family C of t-subsets is REALIZABLE at depth q = t-k iff the system
of its q leading-coefficient functionals (order-(t-1-j) divided differences,
j = 0..q-1) has kernel STRICTLY larger than RS_k. Kernel always contains
RS_k (dim k); kernel dim > k  <=>  a word exists whose list contains one
codeword per class member  <=>  K(s,k,t) >= |C|.

Known: additive freezing realizes m_struct-scale families at every q;
multiplicative moment-freezing realizes the GS class at q=1 and is DEAD at
q=2 (kernel = RS exactly). The hunt: HYBRIDS that pay 1/s once (frozen
product) and get the second degree drop from coset structure (rung-style).

Candidates at (s, k, t=k+2):
  A  GS-2 moment classes {sum i, sum i^2 frozen}      [control: expect DEAD]
  C  all antipodal-pair sets (t/2 pairs {i, i+s/2})   [structure only]
  B  pair sets with frozen product  = GS class on the PAIR space
     {J subset Z_{s/2}, |J| = t/2 : sum J == c (mod s/2)}   [main candidate]
  E  mu_4-quadruple unions + one disjoint pair, +/- frozen product (s=32)

Early-exit incremental Gaussian elimination mod p: processing stops the
moment rank hits n-k (death certificate). A family is a HIT iff after ALL its
rows the rank is still < n-k. Care: a hit is only interesting if |C| beats
the additive value at the cell (tiny classes are trivially 'realizable').

s=16 analog runs first — hits there are CPU-decodable and can be compared to
the unexplained K(16,6,8) = 14 (additive value 6).
"""
import argparse
import random
from itertools import combinations

import vanish


def modinv(a, p):
    return pow(int(a) % p, p - 2, p)


def functionals(T, k, dom, p):
    """The (t-k) leading-coefficient functionals of the index set T:
    row_j[x] = (-1)^j sigma_j(T\\x) / prod_{y in T\\x}(x - y)."""
    t = len(T)
    rows = []
    for j in range(t - k):
        row = [0] * len(dom)
        for xi in T:
            x = dom[xi]
            others = [dom[y] for y in T if y != xi]
            d = 1
            for y in others:
                d = d * ((x - y) % p) % p
            sig = [1] + [0] * j
            for y in others:
                for jj in range(min(j, len(sig) - 1), 0, -1):
                    sig[jj] = (sig[jj] + y * sig[jj - 1]) % p
            row[xi] = pow(-1, j, p) * sig[j] % p * modinv(d, p) % p
        rows.append(row)
    return rows


class RREF:
    """Incremental row reduction mod p with early exit at a rank ceiling."""

    def __init__(self, n, p):
        self.rows, self.piv, self.n, self.p = [], [], n, p

    def add(self, row):
        r, p = row[:], self.p
        for i, pc in enumerate(self.piv):
            if r[pc]:
                f = r[pc]
                br = self.rows[i]
                r = [(a - f * b) % p for a, b in zip(r, br)]
        for c in range(self.n):
            if r[c]:
                inv = modinv(r[c], p)
                self.rows.append([a * inv % p for a in r])
                self.piv.append(c)
                return True
        return False

    @property
    def rank(self):
        return len(self.rows)


def test_family(name, sets, k, dom, p, ceiling):
    """Returns (verdict, rank, n_processed). ceiling = n - k (death rank)."""
    rr = RREF(len(dom), p)
    for i, T in enumerate(sets):
        for row in functionals(T, k, dom, p):
            rr.add(row)
        if rr.rank >= ceiling:
            print(f"  {name:<38} |C|={len(sets):<6} DEAD "
                  f"(rank {rr.rank} = n-k after {i + 1} sets)")
            return False, rr.rank, i + 1
    print(f"  {name:<38} |C|={len(sets):<6} *** HIT *** "
          f"(rank {rr.rank} < {ceiling}; kernel dim {len(dom) - rr.rank} > k={k})")
    return True, rr.rank, len(sets)


def pair_families(s, t):
    """Antipodal-pair candidates: pairs {i, i + s/2}; T = t/2 of them.
    Frozen product <=> frozen sum of pair indices mod s/2."""
    h = s // 2
    m = t // 2
    all_sets, classes = [], {}
    for J in combinations(range(h), m):
        T = tuple(sorted([j for i in J for j in (i, i + h)]))
        all_sets.append(T)
        classes.setdefault(sum(J) % h, []).append(T)
    return all_sets, classes


def quad_families(s, t):
    """s=32 only: 4 mu_4-quadruples {j, j+8, j+16, j+24} + one disjoint
    antipodal pair; grouped by total exponent-sum mod 32."""
    assert s == 32 and t == 18
    all_sets, classes = [], {}
    for Q in combinations(range(8), 4):
        quad_pts = [x for j in Q for x in (j, j + 8, j + 16, j + 24)]
        for i in range(16):
            if i % 8 in Q:
                continue
            T = tuple(sorted(quad_pts + [i, i + 16]))
            all_sets.append(T)
            classes.setdefault(sum(T) % 32, []).append(T)
    return all_sets, classes


def gs2_sample(s, t, c1, c2, m, rng):
    out = []
    while len(out) < m:
        T = tuple(sorted(rng.sample(range(s), t)))
        if sum(T) % s == c1 and sum(i * i for i in T) % s == c2:
            out.append(T)
    return out


def run(p, s, k):
    t = k + 2
    dom = list(vanish.subgroup(p, s))
    ceiling = s - k
    print(f"\n=== hybrid rank tests: (s={s}, k={k}, t={t}), q=2, p={p} "
          f"(death rank = n-k = {ceiling}) ===")
    lam = vanish.rung_lambda_e(p, s, t, 2)
    print(f"  [context: additive bucket_e = {vanish.bucket_e(p, s, t, lam)}, "
          f"m_struct = {vanish.m_struct(s, t, 2)}]")

    rng = random.Random(0)
    # A: GS-2 moment control (sampled; sampling only STRENGTHENS a death verdict)
    ctrl = gs2_sample(s, t, 0, 0, 60, rng)
    test_family("A: GS-2 moments (control)", ctrl, k, dom, p, ceiling)

    # C: all antipodal-pair sets
    all_pairs, classes = pair_families(s, t)
    test_family("C: all antipodal-pair sets", all_pairs, k, dom, p, ceiling)

    # B: frozen-product pair classes (every c)
    hits = []
    for c in sorted(classes):
        hit, rank, _ = test_family(f"B: pair-hybrid class c={c}",
                                   classes[c], k, dom, p, ceiling)
        if hit:
            hits.append((c, classes[c], rank))

    # E: quadruple variants (s=32 only)
    if s == 32:
        qall, qcls = quad_families(s, t)
        test_family("E: quads+pair (no freezing)", qall, k, dom, p, ceiling)
        for c in sorted(qcls):
            hit, rank, _ = test_family(f"E: quads+pair class c={c}",
                                       qcls[c], k, dom, p, ceiling)
            if hit:
                hits.append((("quad", c), qcls[c], rank))
    return hits, dom


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--p16", type=int, default=65537)
    ap.add_argument("--p32", type=int, default=2130706433)
    a = ap.parse_args()

    hits16, dom16 = run(a.p16, 16, 6)
    hits32, dom32 = run(a.p32, 32, 16)
    for c, sets, rank in hits32:
        print(f"\n  s=32 HIT: class {c}, |C|={len(sets)}, kernel dim "
              f"{32 - rank} — PRE-REGISTERED: K(32,16,18) >= {len(sets)} "
              f"(vs additive 35); construct+decode on GPU to confirm exactness")
    # decode any s=16 hit on CPU: extract the word, measure the actual list
    for c, sets, rank in hits16:
        p, k, t = a.p16, 6, 8
        # kernel vector not in RS_k: solve via full RREF on the family rows
        rows = [r for T in sets for r in functionals(T, k, dom16, p)]
        # kernel basis by free-variable back-substitution
        rr = RREF(16, p)
        for r in rows:
            rr.add(r)
        # reduce a generic kernel vector: brute-force via nullspace of stacked matrix
        import numpy as np
        A = np.array(rr.rows, dtype=object)
        piv = rr.piv
        free = [c_ for c_ in range(16) if c_ not in piv]
        # RREF rows are not fully reduced upward; do full elimination
        M = [r[:] for r in rr.rows]
        for i in range(len(M) - 1, -1, -1):
            for i2 in range(i):
                f = M[i2][piv[i]]
                if f:
                    M[i2] = [(x - f * y) % p for x, y in zip(M[i2], M[i])]
        rs_basis = [[pow(x, j, p) for x in dom16] for j in range(k)]
        for fc in free:
            v = [0] * 16
            v[fc] = 1
            for ri, pc in enumerate(piv):
                v[pc] = (-M[ri][fc]) % p
            # reduce v mod RS_k: check independence by rank test
            rr2 = RREF(16, p)
            for b in rs_basis:
                rr2.add(b)
            if rr2.add(v):     # independent of the code -> candidate word
                L = vanish.list_decode(p, dom16, k, [int(x) for x in v], t)
                print(f"\n  s=16 HIT DECODED: class c={c}, |C|={len(sets)}, "
                      f"actual list = {len(L)}  "
                      f"[additive value 6; optimizer found 14]")
                break
