"""
Experiment 33: certify the 9 second-order cases of the conditional-count lemma.

For every solution J of every contributing class at the 9 deviation primes,
compute the EXACT char-0 element (mod-32-correct fold this time)
    W(J) = 2 * sum_{j in J} zeta^{2j} + sum_{a in sup} zeta^{2a}  in Z[zeta_16].
Main-term solutions have W = 0 identically. Claim to certify: every extra
solution has W != 0 and p | N_16(W) — a genuine level-16 kernel accident —
and the level-16 norm bound (sum c^2)^4 explains why deviations exist only
at small primes.
"""
import json
import numpy as np
from itertools import combinations, product
from collections import defaultdict
import vanish

half = 16
MISMATCH = [3137, 3457, 3617, 4001, 4801, 5569, 5857, 4129, 7937]
# (5857/4129/7937 have w4/w8 entries beyond pure-geometry; include for coverage)

def Wvec(J, sup):
    """exact Z[zeta_16] coefficients (basis eta^0..eta^7), exponents mod 32."""
    v = [0] * 8
    for expo, c in [(2 * j, 2) for j in J] + [(2 * a, 1) for a in sup]:
        e = expo % 32
        sgn = 1
        if e >= 16:
            e -= 16; sgn = -sgn     # zeta^{e} = -zeta^{e-16}
        v[e // 2] += sgn * c        # even zeta-exponent e in [0,16) = eta^{e/2}
    return v

emb = np.exp(2j * np.pi * np.outer(np.arange(8), np.arange(1, 16, 2)) / 16)

def norm16(v):
    vals = np.array(v, dtype=complex) @ emb
    n = np.prod(vals)
    r = int(round(abs(n.real)))
    assert abs(n.imag) < 1e-6 * max(1, abs(n.real)) + 1e-6
    return r

grand = True
for p in sorted(set(MISMATCH)):
    G = vanish.subgroup(p, 32)
    pows = [pow(G[1], i, p) for i in range(half)]
    eta = [pow(G[1], 2 * j, p) for j in range(half)]
    A8 = defaultdict(list)
    for c in product((-1, 0, 1), repeat=8):
        A8[sum(ci * pows[i] for i, ci in enumerate(c)) % p].append(c)
    main = sec = bad = 0
    max_n16 = 0
    for c in product((-1, 0, 1), repeat=8):
        val = sum(ci * pows[i + 8] for i, ci in enumerate(c)) % p
        for a in A8.get((p - val) % p, []):
            eps = a + c
            w = sum(1 for e in eps if e)
            if w == 0 or w % 2:
                continue
            sup = [i for i, e in enumerate(eps) if e]
            T = [(pows[i] if e > 0 else p - pows[i]) for i, e in enumerate(eps) if e]
            e2T = 0
            for i in range(len(T)):
                for j in range(i + 1, len(T)):
                    e2T = (e2T + T[i] * T[j]) % p
            Z = [i for i, e in enumerate(eps) if e == 0]
            m = (16 - w) // 2
            for J in combinations(Z, m):
                if sum(eta[j] for j in J) % p != e2T:
                    continue
                Wv = Wvec(J, sup)
                if all(x == 0 for x in Wv):
                    main += 1
                else:
                    n = norm16(Wv)
                    if n != 0 and n % p == 0:
                        sec += 1
                        max_n16 = max(max_n16, n)
                    else:
                        bad += 1
    ok = bad == 0
    grand &= ok
    print(f"p={p}: main-term sols {main}, certified 2nd-order (p | N16(W)) {sec}, "
          f"UNEXPLAINED {bad}  [{'OK' if ok else 'FAIL'}]"
          + (f"; largest N16 = {max_n16:,}" if sec else ""))
print("\nALL SOLUTIONS EXPLAINED (main term + certified level-16 accidents):",
      grand)
