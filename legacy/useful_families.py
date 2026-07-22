"""
Tools for exploring (G, r, q)-useful families (Arnon-Boneh-Fenzi 2026/680, Def C.3;
generalizing KKH26).

Setting:
  G = multiplicative subgroup of order s in F_p (requires s | p-1), or abstractly
      the s-th roots of unity in the cyclotomic ring Z[zeta_s].
  A family F of r-subsets of G is (G, r, q)-useful if the top q elementary symmetric
  functions e_1, ..., e_q are constant across the family (values lambda_1..lambda_q).
  Lemma C.5: such a family gives a word f with |Lambda(RS[F,L,k], 1 - r/s, f)| >= |F|
  whenever (r-q-1)m < k <= rm, n = |L| = m*s.

Two computation modes:
  * F_p mode: exact bucket histograms of subsets keyed by (e_1..e_q) mod p.
    Captures both "structural" (characteristic-0) and "arithmetic accident"
    (p-specific) collisions.
  * Z[zeta_s] mode (s = 2^a only): exact arithmetic in the cyclotomic ring using the
    integral basis {zeta^0..zeta^{s/2-1}} with zeta^(j + s/2) = -zeta^j.
    Buckets here = families valid over EVERY field containing s-th roots of unity
    (with the canonical reduction Z[zeta_s] -> F_p). These are the structural families.
"""

from itertools import combinations
from math import comb
from collections import Counter


# ---------------------------------------------------------------------------
# Finite field / subgroup helpers
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % q == 0:
            return n == q
    d, t = n - 1, 0
    while d % 2 == 0:
        d //= 2
        t += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(t - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def primes_1_mod(s: int, count: int, start: int = 2):
    """First `count` primes p ≡ 1 (mod s), p > start."""
    out = []
    p = start + 1
    p += (1 - p) % s
    while len(out) < count:
        if is_prime(p):
            out.append(p)
        p += s
    return out


def find_generator(p: int) -> int:
    """Generator of F_p^*."""
    fac = []
    m = p - 1
    d = 2
    while d * d <= m:
        if m % d == 0:
            fac.append(d)
            while m % d == 0:
                m //= d
        d += 1
    if m > 1:
        fac.append(m)
    for g in range(2, p):
        if all(pow(g, (p - 1) // q, p) != 1 for q in fac):
            return g
    raise ValueError("no generator")


def subgroup(p: int, s: int):
    """Elements of the order-s subgroup of F_p^*, as [w^0, w^1, ..., w^(s-1)]
    where w is a canonical generator of the subgroup."""
    assert (p - 1) % s == 0
    g = find_generator(p)
    w = pow(g, (p - 1) // s, p)
    els = [pow(w, j, p) for j in range(s)]
    assert len(set(els)) == s
    return els


# ---------------------------------------------------------------------------
# Z[zeta_s] arithmetic, s = 2^a.
# Elements represented as tuples of s//2 ints (coefficients over the basis
# zeta^0 .. zeta^(s/2 - 1)), using zeta^(j+s/2) = -zeta^j.
# ---------------------------------------------------------------------------

def zeta_basis_vec(j: int, s: int):
    half = s // 2
    j %= s
    v = [0] * half
    if j >= half:
        v[j - half] = -1
    else:
        v[j] = 1
    return v


def zeta_mul_by_power(vec, j: int, s: int):
    """Multiply an element (coeff vector) by zeta^j."""
    half = s // 2
    j %= s
    out = [0] * half
    for t, c in enumerate(vec):
        if c == 0:
            continue
        e = t + j
        sign = 1
        while e >= half:
            e -= half
            sign = -sign
        out[e] += sign * c
    return out


def zeta_reduce_mod_p(vec, p: int, w: int):
    """Canonical reduction Z[zeta_s] -> F_p sending zeta -> w (an s-th root in F_p)."""
    acc = 0
    x = 1
    for c in vec:
        acc = (acc + c * x) % p
        x = x * w % p
    return acc


# ---------------------------------------------------------------------------
# Vanishing polynomial coefficients
# ---------------------------------------------------------------------------

def vanishing_top_coeffs_fp(subset_els, q: int, p: int):
    """Top-q coefficients of prod (Y - alpha) over F_p, i.e. (e_1, ..., e_q) mod p
    (up to sign, which is constant and therefore irrelevant for bucketing;
    we return the elementary symmetric values e_i themselves)."""
    e = [0] * (q + 1)
    e[0] = 1
    cnt = 0
    for a in subset_els:
        cnt += 1
        top = min(cnt, q)
        for i in range(top, 0, -1):
            e[i] = (e[i] + a * e[i - 1]) % p
    return tuple(e[1:q + 1])


def vanishing_top_coeffs_zeta(subset_exps, q: int, s: int):
    """Top-q elementary symmetric functions of {zeta^j : j in subset_exps} in Z[zeta_s].
    Returns a tuple of coefficient-vector tuples."""
    half = s // 2
    e = [None] * (q + 1)
    e[0] = [0] * half
    e[0][0] = 1  # the constant 1
    for i in range(1, q + 1):
        e[i] = [0] * half
    cnt = 0
    for j in subset_exps:
        cnt += 1
        top = min(cnt, q)
        for i in range(top, 0, -1):
            prod = zeta_mul_by_power(e[i - 1], j, s)
            e[i] = [x + y for x, y in zip(e[i], prod)]
    return tuple(tuple(v) for v in e[1:q + 1])


# ---------------------------------------------------------------------------
# Exhaustive bucket histograms (small s)
# ---------------------------------------------------------------------------

def buckets_fp(p: int, s: int, r: int, q: int):
    """Counter mapping (e_1..e_q) mod p -> #subsets. Exhaustive over C(s, r) subsets."""
    els = subgroup(p, s)
    cnt = Counter()
    for S in combinations(els, r):
        cnt[vanishing_top_coeffs_fp(S, q, p)] += 1
    return cnt


def buckets_zeta(s: int, r: int, q: int):
    """Counter mapping (e_1..e_q) in Z[zeta_s] -> #subsets, and a dict storing one
    (or all, if collect=True) witness subsets per key."""
    cnt = Counter()
    reps = {}
    for S in combinations(range(s), r):
        key = vanishing_top_coeffs_zeta(S, q, s)
        cnt[key] += 1
        reps.setdefault(key, []).append(S) if cnt[key] <= 400 else None
    return cnt, reps


# ---------------------------------------------------------------------------
# Baselines from the paper (for s = 2^a)
# ---------------------------------------------------------------------------

def antipodal_baseline(s: int, r: int):
    """Corollary C.7 (KKH26): q=1 family size."""
    if r % 2 == 0:
        return comb(s // 2, r // 2)
    return comb(s // 2 - 1, (r - 1) // 2)


def coset_chain_baseline(s: int, r: int, q: int):
    """Best size from iterated order-2 coset (antipodal) recursion achieving
    usefulness parameter >= q, for s = 2^a. Levels give q = 2^t - 1 with size
    C(s/2^t, r/2^t) (r divisible by 2^t). Returns best over achievable t."""
    best = 0
    t = 0
    while True:
        qt = 2 ** t - 1
        if 2 ** t > s or qt >= r:
            break
        if qt >= q and r % (2 ** t) == 0:
            best = max(best, comb(s // 2 ** t, r // 2 ** t))
        t += 1
    return best
