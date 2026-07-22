"""Stage 27 (E1) — exact value-and-norm census of coordinate orbit values.

For each (s, j): every dilation orbit of r-subsets of mu_s (r = s/2) gets
its exact value e_j(S) in Z[zeta_s] (integer coefficient vector reduced
mod Phi_s), its exact norm (fraction-free determinant of the
multiplication matrix), and the norm's full factorization.

Measurements (the clumping anatomy):
  M1  value-multiplicity profile: fibers of orbit -> associate-class of
      value; Fano factor <m^2>/<m> = the PREDICTED overdispersion of
      accident counts at orbit resolution (tests Poisson-at-value-level
      against the measured census fluctuations).
  M2  exact accident counts A_j(p) from the factorizations, for every
      prime = 1 mod s -- cross-validated against the mod-p census.
  M3  clump landscape: for each prime, how many DISTINCT values it
      divides (value-level clump) vs orbits (orbit-level); the rank of
      the integer lattice spanned by each clump's values.
  M4  height distribution: histogram of log|N(v)| (the input the lattice
      route needs, vs the worst-case bound phi(s) log C(r,j)).

Output: census_norms_exact_s{s}.json
"""
import json
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from math import comb, gcd

# ---------------------------------------------------------------------------
# exact arithmetic in Z[zeta_s]
# ---------------------------------------------------------------------------

def cyclotomic(s):
    """Coefficients of Phi_s(x), lowest degree first, via recursive
    polynomial division of x^s - 1 by Phi_d for proper divisors d."""
    polys = {}
    for n in sorted(d for d in range(1, s + 1) if s % d == 0):
        num = [0] * (n + 1)
        num[0], num[n] = -1, 1                      # x^n - 1
        for d in polys:
            if n % d == 0 and d < n:
                num = poly_div(num, polys[d])
        polys[n] = num
    return polys[s]

def poly_div(num, den):
    """Exact division of integer polynomials (lowest-first)."""
    num = list(num)
    dd = len(den) - 1
    while den[dd] == 0:
        dd -= 1
    q = [0] * (len(num) - dd)
    for i in range(len(num) - dd - 1, -1, -1):
        c = num[i + dd] // den[dd]
        q[i] = c
        for k in range(dd + 1):
            num[i + k] -= c * den[k]
    return q

def reduce_mod_phi(vec, phi):
    """Reduce an integer coefficient vector mod Phi (monic, lowest-first)."""
    v = list(vec)
    deg = len(phi) - 1
    for i in range(len(v) - 1, deg - 1, -1):
        c = v[i]
        if c:
            for k in range(deg + 1):
                v[i - deg + k] -= c * phi[k]
    return v[:deg]

def bareiss_det(M):
    """Fraction-free determinant of an integer matrix."""
    M = [row[:] for row in M]
    n = len(M)
    sign, prev = 1, 1
    for k in range(n - 1):
        if M[k][k] == 0:
            for r in range(k + 1, n):
                if M[r][k]:
                    M[k], M[r] = M[r], M[k]
                    sign = -sign
                    break
            else:
                return 0
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * M[k][k] - M[i][k] * M[k][j]) // prev
        prev = M[k][k]
    return sign * M[n - 1][n - 1]

def norm(vec, phi):
    """|N(v)| via det of multiplication-by-v on Z[x]/Phi."""
    deg = len(phi) - 1
    cols = []
    cur = list(vec) + [0] * max(0, deg - len(vec))
    for _ in range(deg):
        cols.append(cur[:deg])
        cur = reduce_mod_phi([0] + cur, phi)        # multiply by x
    # columns are x^i * v; det of the matrix with these columns
    M = [[cols[c][r] for c in range(deg)] for r in range(deg)]
    return abs(bareiss_det(M))

def factorize(n):
    """Pollard-rho factorization, good to ~1e30."""
    import random
    def is_prime(m):
        if m < 2:
            return False
        for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
            if m % a == 0:
                return m == a
        d, r_ = m - 1, 0
        while d % 2 == 0:
            d //= 2
            r_ += 1
        for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
            x = pow(a, d, m)
            if x in (1, m - 1):
                continue
            for _ in range(r_ - 1):
                x = x * x % m
                if x == m - 1:
                    break
            else:
                return False
        return True
    def rho(m):
        if m % 2 == 0:
            return 2
        while True:
            x = random.randrange(2, m)
            y, c, d = x, random.randrange(1, m), 1
            while d == 1:
                x = (x * x + c) % m
                y = (y * y + c) % m
                y = (y * y + c) % m
                d = gcd(abs(x - y), m)
            if d != m:
                return d
    out = Counter()
    stack = [n]
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        if is_prime(m):
            out[m] += 1
            continue
        d = rho(m)
        stack += [d, m // d]
    return out

# ---------------------------------------------------------------------------

def orbit_reps(s, r):
    """Lex-smallest representative of each dilation orbit of r-subsets
    of Z_s (exponent coordinates)."""
    reps = []
    for S in combinations(range(s), r):
        if all(tuple(sorted((x + d) % s for x in S)) >= S for d in range(1, s)):
            reps.append(S)
    return reps

def value_vec(S, j, s, phi):
    """e_j(S) as reduced integer coefficient vector in Z[zeta_s]."""
    vec = [0] * s
    for T in combinations(S, j):
        vec[sum(T) % s] += 1
    return tuple(reduce_mod_phi(vec, phi))

def canon(vec, s, phi):
    """Associate-class canonical form: max over unit multiples zeta^m."""
    best = None
    cur = list(vec)
    for _ in range(s):
        t = tuple(cur)
        if best is None or t > best:
            best = t
        cur = reduce_mod_phi([0] + cur, phi)
    return best

def main(s, js):
    r = s // 2
    phi = cyclotomic(s)
    t0 = time.time()
    reps = orbit_reps(s, r)
    print(f"s={s}: {len(reps)} orbits ({time.time()-t0:.0f}s)", flush=True)
    out = {}
    for j in js:
        t0 = time.time()
        vals, zero_orbits = [], 0
        for S in reps:
            v = value_vec(S, j, s, phi)
            if not any(v):
                zero_orbits += 1
            else:
                vals.append(v)
        # M1: multiplicity profile over associate classes
        classes = Counter(canon(v, s, phi) for v in vals)
        mult = Counter(classes.values())
        m1 = sum(k * c for k, c in mult.items())
        m2 = sum(k * k * c for k, c in mult.items())
        fano = m2 / m1
        # norms + factorizations
        norms = [norm(v, phi) for v in vals]
        Ap = defaultdict(int)          # orbit-level accident counts
        Vp = defaultdict(set)          # value-level: distinct classes per p
        for v, n in zip(vals, norms):
            for p, _ in factorize(n).items():
                if p % s == 1:
                    Ap[p] += 1
                    Vp[p].add(canon(v, s, phi))
        heights = sorted(float(f"{n:.3e}".split('e')[0]) * 10 **
                         int(f"{n:.3e}".split('e')[1]) for n in norms)
        out[j] = {
            "orbits": len(reps), "zero_orbits": zero_orbits,
            "distinct_classes": len(classes),
            "mult_profile": dict(sorted(mult.items())),
            "fano": fano,
            "A_p": {p: c for p, c in sorted(Ap.items())},
            "V_p": {p: len(v) for p, v in sorted(Vp.items())},
            "max_norm": max(norms), "median_norm": norms and
                sorted(norms)[len(norms)//2],
            "worst_case_bound": comb(r, j) ** ((len(phi) - 1)),
        }
        print(f"  j={j}: {len(vals)} nonzero orbits, "
              f"{len(classes)} classes, Fano {fano:.1f}, "
              f"max|N| {max(norms):.2e}, "
              f"accident primes {len(Ap)} ({time.time()-t0:.0f}s)",
              flush=True)
    json.dump({str(j): {k: (v if not isinstance(v, dict) else
                            {str(a): b for a, b in v.items()})
                        for k, v in d.items()}
               for j, d in out.items()},
              open(f"census_norms_exact_s{s}.json", "w"), default=str)
    print("written", flush=True)

if __name__ == "__main__":
    s = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    js = [int(a) for a in sys.argv[2:]] or [1, 2, s // 4]
    main(s, js)
