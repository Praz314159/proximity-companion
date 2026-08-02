"""The character-sum instrument, v0 (design/character_sums.md):
the complete multiplicative spectrum of the shell value map.

For a good prime p, computes the fiber histogram N(v) = #{R in
shell : A(R) = v} by MITM, then the FULL character spectrum
S(chi) = sum_v N(v) chi(v) for every multiplicative character at
once, as the DFT of N along a discrete-log reindexing. Reports:

  - Parseval: sum_chi |S|^2 = (p-1) * sum_v N(v)^2 (the collision
    second moment) -- internal gate;
  - the factorization identity (the design doc's central formula):
    S(chi) = (1/32) sum_t [z^16] prod_e (1 + z w^te chi(1-zeta^e)),
    verified numerically on sampled characters -- external gate;
  - the spectral profile: max |S(chi)| over chi != 1, the top
    characters BY ORDER (the 2-adic stratification predicts the
    small 2-power-order characters carry the structure), and the
    sqrt-cancellation benchmark sqrt(Z);
  - localization data: max fiber and the fiber at v = 4.

Writes data/value-spectrum-s32/spectrum_p{p}.json.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import vanish  # noqa: E402

OUT = os.path.join(HERE, '..', 'data', 'value-spectrum-s32')
Z = 4544445


def fiber_histogram(p):
    """Dense per-value fiber array N[v] of the shell census at p,
    via the rust MITM kernel (vanish.valuemap_distribution; the
    hand-rolled numpy half tables this replaced live on as the
    reference mirror in analysis/toolkit.py)."""
    dom = vanish.subgroup(p, 32)
    assert pow(dom[1], 16, p) == p - 1
    values, counts = vanish.valuemap_distribution(
        p, 32, list(range(1, 16)), list(range(17, 32)), 16, 0, 1)
    N = np.zeros(p, dtype=np.int64)
    N[np.asarray(values).astype(np.int64)] = np.asarray(counts).astype(np.int64)
    return N, dom


def primitive_root(p):
    fac = set(vanish.factor(p - 1))
    g = 2
    while any(pow(g, (p - 1) // q, p) == 1 for q in fac):
        g += 1
    return g


def spectrum(p):
    N, dom = fiber_histogram(p)
    assert N[0] == 0 and N.sum() == Z
    g = primitive_root(p)
    # reindex N by discrete log: f[i] = N[g^i]
    f = np.empty(p - 1, dtype=np.float64)
    x = 1
    idx = np.empty(p - 1, dtype=np.int64)
    for i in range(p - 1):
        idx[i] = x
        x = x * g % p
    f = N[idx].astype(np.float64)
    S = np.fft.fft(f)          # S[k] = sum_i f[i] e^{-2pi i ik/(p-1)}
    # Parseval gate
    lhs = np.abs(S) ** 2
    ok_parseval = np.isclose(lhs.sum(), (p - 1) * (f ** 2).sum(),
                             rtol=1e-9)
    # factorization identity gate on sampled characters
    E = [e for e in range(32) if e not in (0, 16)]
    dl = np.empty(p, dtype=np.int64)
    dl[idx] = np.arange(p - 1)
    rng = np.random.default_rng(54)
    ok_factor = True
    for k in rng.integers(1, p - 1, 4):
        chi = np.exp(-2j * np.pi * k * dl[[(1 - dom[e]) % p
                                           for e in E]] / (p - 1))
        acc = 0j
        for t in range(32):
            w = np.exp(2j * np.pi * t * np.arange(32) / 32)
            coeffs = np.zeros(31, dtype=complex)
            coeffs[0] = 1.0
            deg = 0
            for e_i, e in enumerate(E):
                c = w[e % 32] * chi[e_i]
                coeffs[1:deg + 2] += c * coeffs[0:deg + 1]
                deg += 1
            acc += coeffs[16]
        acc /= 32
        ok_factor &= np.isclose(acc, S[k], rtol=1e-6, atol=1e-3)
    # spectral profile
    mags = np.abs(S)
    mags[0] = 0
    order = np.argsort(mags)[::-1]
    top = []
    for k in order[:12]:
        ordk = (p - 1) // math.gcd(int(k), p - 1)
        top.append({'k': int(k), 'order': int(ordk),
                    'mag': float(mags[k])})
    outliers = {str(th): int((mags > th * Z).sum())
                for th in (0.01, 0.05, 0.1, 0.25)}
    out = {
        'p': p,
        'outliers_above_frac_of_Z': outliers,
        'S0': int(round(S[0].real)),
        'second_moment': int((N.astype(object) ** 2).sum()),
        'parseval_ok': bool(ok_parseval),
        'factorization_ok': bool(ok_factor),
        'max_gap': float(mags.max()),
        'sqrtZ': float(math.sqrt(Z)),
        'gap_over_sqrtZ': float(mags.max() / math.sqrt(Z)),
        'top_characters': top,
        'max_fiber': int(N.max()),
        'argmax_fiber': int(N.argmax()),
        'fiber_at_4': int(N[4]),
        'image_size': int((N > 0).sum()),
    }
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    for p in (100129, 299969):
        r = spectrum(p)
        path = os.path.join(OUT, f'spectrum_p{p}.json')
        json.dump(r, open(path, 'w'), indent=1)
        print(f"p = {p}: S(1) = {r['S0']:,}  "
              f"gap = {r['max_gap']:.0f} = "
              f"{r['gap_over_sqrtZ']:.1f} sqrt(Z)  "
              f"parseval {r['parseval_ok']}  "
              f"factorization {r['factorization_ok']}")
        print("  top characters (k, order, |S|):")
        for t in r['top_characters'][:8]:
            print(f"    k = {t['k']:>7}  ord = {t['order']:>7}  "
                  f"|S| = {t['mag']:.0f}")
        print(f"  max fiber = {r['max_fiber']:,} at v = "
              f"{r['argmax_fiber']}   fiber(4) = {r['fiber_at_4']:,}")
        print(f"  outliers |S| > frac*Z: "
              f"{r['outliers_above_frac_of_Z']}   second moment = "
              f"{r['second_moment']:,} (Poisson baseline "
              f"{Z + Z*Z//(p-1):,})")


if __name__ == "__main__":
    main()
