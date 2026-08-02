"""The shared kernel toolkit: the numpy-only REFERENCE MIRROR.

Since 2026-07-27 the PRIMARY exact engine is the vanish rust crate
(Cyclo.prod_one_minus / e_vector / eq_int, fold_unit,
foldunit_rank_certificate, valuemap_census / _distribution /
_histogram / _fiber / _fiber_members / _sweep) — new scripts call
vanish directly; this module remains as (a) the independent
reference implementation, parity-enforced by
analysis/verify_parity.py, and (b) the zero-toolchain pod fallback
(numpy only, no vanish import required).

Historically: one audited home for the primitives that were
hand-copied across ~10 scripts (the copy-drift between two of those
caused the odd-doubled confusion of 2026-07-25).

Contents:
  exact negacyclic arithmetic in Z[zeta_{2*half}]  (negamul,
    one_minus, zeta_pow, prod_one_minus_is, e_vector_exact)
  MITM half tables and fiber statistics            (half_tables,
    fiber_counts)
  valuation / fold-unit lattice                    (val_pi, canon,
    logvec_embeddings, foldunit_matrix, solve_m)
  divided-difference firing                        (dd_fires)
  primes and subgroup generators (pure python)     (is_prime, gen_mu)
"""
import cmath
import math

import numpy as np

# ---------------- exact negacyclic ring Z[zeta_{2*half}] ------------


def negamul(u, v, half):
    """Exact product in Z[x]/(x^half + 1); coefficient lists."""
    out = [0] * half
    for i, ui in enumerate(u):
        if ui:
            for j, vj in enumerate(v):
                if vj:
                    k = i + j
                    if k < half:
                        out[k] += ui * vj
                    else:
                        out[k - half] -= ui * vj
    return out


def zeta_pow(e, half):
    """zeta^e on the half basis (zeta of order 2*half)."""
    c = [0] * half
    e %= 2 * half
    if e < half:
        c[e] += 1
    else:
        c[e - half] -= 1
    return c


def one_minus(e, half):
    """1 - zeta^e."""
    z = zeta_pow(e, half)
    return [(1 if i == 0 else 0) - z[i] for i in range(half)]


def prod_one_minus_is(exps, half, target):
    """Exact check: prod_{e in exps} (1 - zeta^e) == target (int)."""
    acc = [1] + [0] * (half - 1)
    for e in exps:
        acc = negamul(acc, one_minus(e, half), half)
    return acc[0] == target and all(x == 0 for x in acc[1:])


def e_vector_exact(exps, half, mmax):
    """Elementary symmetric e_0..e_mmax of {zeta^e} as exact ring
    elements (list of coefficient lists)."""
    es = [[0] * half for _ in range(mmax + 1)]
    es[0] = [1] + [0] * (half - 1)
    for e in exps:
        z = zeta_pow(e, half)
        for m in range(mmax, 0, -1):
            if any(es[m - 1]):
                prod = negamul(es[m - 1], z, half)
                es[m] = [a + b for a, b in zip(es[m], prod)]
    return es


# ---------------- MITM half tables and fiber statistics -------------


def half_tables(dom, hexp, p, level, point=1):
    """The doubling-built (j, sigma, Q) group tables over all subsets
    of `hexp` (exponents into `dom`, the mu_level power list mod p):
    Q = prod (point - dom[e]); sigma = sum of exponents mod level.
    Returns {(j, sigma): (Q_array, mask_array)}."""
    n = len(hexp)
    q = np.zeros(1 << n, dtype=np.uint64)
    size = np.zeros(1 << n, dtype=np.int8)
    esum = np.zeros(1 << n, dtype=np.int16)
    q[0] = 1
    vals = [(point - dom[e]) % p for e in hexp]
    for m in range(1, 1 << n):
        b = m & -m
        i = b.bit_length() - 1
        r = m ^ b
        q[m] = (q[r] * np.uint64(vals[i])) % np.uint64(p)
        size[m] = size[r] + 1
        esum[m] = (esum[r] + hexp[i]) % level
    masks = np.arange(1 << n, dtype=np.int64)
    g = {}
    for j in range(n + 1):
        sj = size == j
        for s_ in range(level):
            sel = sj & (esum == s_)
            if sel.any():
                g[(j, s_)] = (q[sel], masks[sel])
    return g


def fiber_counts(vals):
    """(multiplicities, distinct values) of a uint64 array."""
    vals = np.sort(vals)
    edge = np.nonzero(np.diff(vals))[0]
    starts = np.concatenate(([0], edge + 1))
    return np.diff(np.concatenate((starts, [len(vals)]))), \
        vals[starts]


# ---------------- valuation and the fold-unit lattice ---------------


def val_pi(e, s):
    """v_pi(1 - zeta_s^e), pi = 1 - zeta_s, s a power of two;
    e = s/2 (the element -1) gives s/2."""
    g = math.gcd(e, s)
    order = s // g
    return (s // 2) // (1 << (order.bit_length() - 2))


def canon(f, level):
    """Fold-unit canonical index: (index in 1..level/4-ish, sign);
    (None, 0) for the torsion unit at f = level/4."""
    quarter = level // 4
    if f == quarter:
        return None, 0
    return (f, 1) if f < quarter else (level // 2 - f, -1)


def logvec_embeddings(e, level):
    """log|sigma_m(1 - zeta_level^e)| over one embedding per
    conjugate pair (m odd, m < level/2)."""
    ms = [m for m in range(1, level // 2) if m % 2 == 1]
    return np.array([math.log(abs(
        1 - cmath.exp(2j * math.pi * m * e / level))) for m in ms])


def foldunit_matrix(level):
    """Columns = log vectors of the free fold units u_1..u_{q-1},
    q = level/4 (u_e = (1 - zeta^{e + level/2}) / (1 - zeta^e))."""
    cols = [logvec_embeddings((e + level // 2) % level, level)
            - logvec_embeddings(e, level)
            for e in range(1, level // 4)]
    return np.stack(cols, axis=1)


def solve_m(logC, M, pinv, resid_tol=1e-8, int_tol=1e-6):
    """Unique integer exponent vector of logC over the fold-unit
    lattice, or None (non-member / non-integer)."""
    m = pinv @ logC
    if np.linalg.norm(M @ m - logC) > resid_tol:
        return None
    mi = np.rint(m)
    if np.max(np.abs(m - mi)) > int_tol:
        return None
    return mi.astype(int)


# ---------------- divided-difference firing -------------------------


def dd_fires(nodes_idx, dom, w, p):
    """Top divided difference of the word w over the given node
    indices vanishes mod p (batch inversion)."""
    n = len(nodes_idx)
    xs = [dom[i] for i in nodes_idx]
    dens = []
    for i in range(n):
        d = 1
        for j in range(n):
            if j != i:
                d = d * ((xs[i] - xs[j]) % p) % p
        dens.append(d)
    pref = [1] * (n + 1)
    for i in range(n):
        pref[i + 1] = pref[i] * dens[i] % p
    inv_all = pow(pref[n], p - 2, p)
    invs = [0] * n
    for i in range(n - 1, -1, -1):
        invs[i] = inv_all * pref[i] % p
        inv_all = inv_all * dens[i] % p
    c = 0
    for i in range(n):
        c = (c + w[nodes_idx[i]] * invs[i]) % p
    return c == 0


# ---------------- primes and generators (pod-friendly) --------------


def is_prime(n):
    if n < 2:
        return False
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % a == 0:
            return n == a
        d, r = n - 1, 0
        while d % 2 == 0:
            d //= 2
            r += 1
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def gen_mu(p, n):
    """A generator of the order-n subgroup of F_p^x (n | p-1)."""
    assert (p - 1) % n == 0
    fac = set()
    m = p - 1
    d = 2
    while d * d <= m:
        while m % d == 0:
            fac.add(d)
            m //= d
        d += 1
    if m > 1:
        fac.add(m)
    a = 2
    while any(pow(a, (p - 1) // q, p) == 1 for q in fac):
        a += 1
    g = pow(a, (p - 1) // n, p)
    assert pow(g, n // 2, p) == p - 1
    return g
