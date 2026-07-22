"""
Experiment 1: executable verification of Lemma C.5 / Corollaries C.6, C.7
(eprint 2026/680, Appendix C).

We instantiate a real Reed-Solomon code RS[F_p, L, k] with L the smooth subgroup of
order n = m*s, build the word f(x) = sum_{i=0}^{q} (-1)^i lambda_i x^{(r-i)m}, and for
every S in a useful family check *numerically*:
  (a) Delta(f, u_S) = 1 - r/s exactly, where u_S(x) = V_S(x^m) - f(x)
      (agreement exactly on psi^{-1}(S), i.e. r*m points);
  (b) all u_S are pairwise distinct as words;
  (c) on a random sample of S: u_S is a codeword (interpolated degree < k);
  (d) negative control: with k just below the window (r-q-1)m < k, (c) fails.
Together: |Lambda(RS[F,L,k], 1 - r/s, f)| >= |family|.
"""

import random
import sys
from itertools import combinations
from math import comb

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from useful_families import subgroup

random.seed(0)

p = 193          # 192 = 3 * 64, so F_193 has a smooth subgroup of order 64
n = 64
s = 16
m = n // s       # 4
assert (p - 1) % n == 0

L = subgroup(p, n)
G = sorted(set(pow(x, m, p) for x in L))
assert len(G) == s
xmL = [pow(x, m, p) for x in L]

print(f"p={p}, n={n}, s={s}, m={m}, |L|={len(L)}, |G|={len(G)}")
overall_ok = True


def vanishing_poly(subset, p):
    """Coefficients (low->high) of prod (Y - alpha)."""
    coeffs = [1]
    for a in subset:
        coeffs = [(c2 - a * c1) % p for c1, c2 in zip(coeffs + [0], [0] + coeffs)]
    return coeffs


def poly_eval(coeffs, x, p):
    acc = 0
    for c in reversed(coeffs):
        acc = (acc * x + c) % p
    return acc


def interpolated_degree(vals, xs, p):
    """Degree of unique interpolant through (xs, vals). O(len^2)."""
    nn = len(xs)
    coeffs = [0] * nn
    for i in range(nn):
        num = [1]
        denom = 1
        for j in range(nn):
            if j == i:
                continue
            num = [(c2 - xs[j] * c1) % p for c1, c2 in zip(num + [0], [0] + num)]
            denom = denom * (xs[i] - xs[j]) % p
        scale = vals[i] * pow(denom, p - 2, p) % p
        for t, cn in enumerate(num):
            coeffs[t] = (coeffs[t] + scale * cn) % p
    return max((i for i, c in enumerate(coeffs) if c), default=-1)


def run_case(name, r, q, k, family, lambdas, expect_ok=True, sample=20):
    global overall_ok
    assert (r - q - 1) * m < k or not expect_ok, "k must be in the C.5 window"
    lam = [1] + list(lambdas)
    fvals = [sum((-1) ** i * lam[i] * pow(x, (r - i) * m, p) for i in range(q + 1)) % p
             for x in L]

    words = set()
    dist_ok = True
    for S in family:
        V = vanishing_poly(S, p)
        evG = {g: poly_eval(V, g, p) for g in G}
        agree = sum(1 for xm in xmL if evG[xm] == 0)
        if agree != r * m:
            dist_ok = False
        words.add(tuple(evG[g] for g in G))  # u_S + f is det. by V|G; distinctness key
    distinct_ok = len(words) == len(family)

    deg_ok = True
    for S in random.sample(family, min(sample, len(family))):
        V = vanishing_poly(S, p)
        uvals = [(poly_eval(V, xmL[i], p) - fvals[i]) % p for i in range(n)]
        if not interpolated_degree(uvals, L, p) < k:
            deg_ok = False

    ok = dist_ok and distinct_ok and deg_ok
    verdict = "OK" if ok == expect_ok else "UNEXPECTED"
    if ok != expect_ok:
        overall_ok = False
    print(f"[{name}] r={r} q={q} k={k} |family|={len(family)} delta={1 - r / s:.4f}  "
          f"agree==rm: {dist_ok}  distinct: {distinct_ok}  deg<k (sampled): {deg_ok}  "
          f"=> list >= {len(words)} vs |F|={p}   [{verdict}, expected "
          f"{'pass' if expect_ok else 'FAIL'}]")


# --- Corollary C.6 (q=0): all r-subsets, k in ((r-1)m, rm] -------------------
r = 8
fam = list(combinations(G, r))
print(f"\nCorollary C.6: q=0, family = all C({s},{r}) = {comb(s, r)} subsets, "
      f"k = (r-1)m+1 = {(r - 1) * m + 1}")
run_case("C.6", r, 0, (r - 1) * m + 1, fam, [])

# --- Corollary C.7 (q=1): antipodal unions, k in ((r-2)m, rm] ----------------
pairs = []
seen = set()
for a in G:
    if a not in seen:
        b = (p - a) % p
        assert b in G, "G must be closed under negation (s even)"
        seen.update((a, b))
        pairs.append((a, b))
fam1 = [tuple(x for pr in ch for x in pr) for ch in combinations(pairs, r // 2)]
assert all(sum(S) % p == 0 for S in fam1)
print(f"\nCorollary C.7: q=1 antipodal, family = C({s // 2},{r // 2}) = "
      f"{comb(s // 2, r // 2)}, k = (r-2)m+1 = {(r - 2) * m + 1} (deeper below capacity)")
run_case("C.7", r, 1, (r - 2) * m + 1, fam1, [0])

# --- Negative controls -------------------------------------------------------
print("\nNegative control 1: q=0 with k = (r-1)m (just below window) -> deg check fails")
run_case("neg1", r, 0, (r - 1) * m, fam[:60], [], expect_ok=False)

print("\nNegative control 2: q=1 window k=(r-2)m+1 but family with e_1 NOT fixed")
fam_bad = [S for S in fam if sum(S) % p != 0][:60]
run_case("neg2", r, 1, (r - 2) * m + 1, fam_bad, [0], expect_ok=False)

print(f"\n{'ALL CHECKS AS EXPECTED' if overall_ok else 'SOMETHING UNEXPECTED — investigate'}")
