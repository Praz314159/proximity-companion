#!/usr/bin/env python3
r"""Gate: unique core, the exact class law, and sharpened exactness
(streamlined notes v2, ch. 2: prime:core, prime:classlaw,
prime:aaexact). Hardened standard.

  B1 (prime:core, exhaustive): all 3^8 = 6,561 antipode-free subsets
      of mu_16, e_1 injective and nonzero on nonempty sets, in the
      ring (Cyclo, no reduction anywhere).
  B2 (prime:classlaw, exhaustive at (16,8)): every value class of the
      additive coordinate has one core B_v (obtained by cancelling
      antipodal pairs), kappa == r mod 2, class size exactly
      C(8 - kappa, (8 - kappa)/2), zero bucket = all-pairs = 70.
  B3 (metamorphic): the class-size histogram is invariant under
      dilation of the domain (e_1(uS) = u e_1(S)).
  B4 (prime:aaexact + the class law under reduction, store-coupled):
      over ALL 23,194 bad-set primes (badset_s32, sha-pinned), the
      measured zero bucket equals the closure prediction
      class_size(0) + sum_w c_w class_size(w) -- the class law
      surviving reduction with kernel corrections; and at 100
      seed-pinned clean primes in [2^31, 2^33] the bucket is exactly
      12,870 = C(16,8): the kernel admits no [-2,2] vector and the
      structure is exact (prime:aaexact instantiated).
  M  (mutation): one corrupted kernel record breaks closure; a fake
      clean prime drawn from the bad set fails the 12,870 pin.

Ported from suite s07(A) (which it supersedes on that sub-audit) and
stage 29's V1/V2, under the hardened standard.
"""

GATE = {
    "labels": ["prime:core", "prime:classlaw", "prime:aaexact"],
    "notes": "v2 ch.2 (the class law; exactness at the additive coordinate)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-minutes",
    "datasets": ["badset_s32 (compressed; canonical gz)"],
    "instruments": ["vanish.Cyclo", "vanish.decompose_many",
                    "vanish.class_size"],
    "supersedes": ["suite/s07_audit.py (sub-audit A)",
                   "landscape/verify_height_mult.py (V1/V2 layers)"],
    "regenerate": "python3 gates/ch2_primes/gate_prime_classlaw.py",
}

import json
import random
import sys
from itertools import combinations, product
from math import comb

import vanish
import sys as _s, os as _o
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
from _lib import pin_file

C = vanish.Cyclo
S16, R16 = 16, 8


def e1(exps):
    v = C([0] * (S16 // 2))
    for e in exps:
        v = v.add(C.monomial(S16, e))
    return v


def core_of(exps):
    s = set(exps)
    return frozenset(e for e in s if (e + 8) % 16 not in s)


def main():
    # B1: unique core, exhaustive over antipode-free subsets
    seen = {}
    n_af = 0
    for choice in product((0, 1, 2), repeat=8):
        B = [e if c == 1 else e + 8 for e, c in enumerate(choice) if c]
        n_af += 1
        key = tuple(e1(B).coeffs())
        assert key not in seen, f"B1 collision: {B} vs {seen[key]}"
        seen[key] = B
        if B:
            assert any(key), f"B1 zero value on nonempty {B}"
    assert n_af == 3 ** 8, "work counter: B1"
    print(f"  B1: e_1 injective + nonzero on all {n_af} antipode-free sets")

    # B2: the class law, exhaustive at (16,8)
    classes = {}
    for Ssub in combinations(range(S16), R16):
        v = tuple(e1(Ssub).coeffs())
        classes.setdefault(v, []).append(Ssub)
    n_zero = len(classes.get(tuple([0] * 8), []))
    assert n_zero == comb(8, 4) == 70, f"B2 zero bucket {n_zero}"
    hist = {}
    for v, subs in classes.items():
        if not any(v):
            continue
        cores = {core_of(S) for S in subs}
        assert len(cores) == 1, f"B2 multiple cores at {v}"
        kappa = len(next(iter(cores)))
        assert kappa % 2 == R16 % 2, "B2 parity"
        assert len(subs) == comb(8 - kappa, (8 - kappa) // 2), \
            f"B2 count at kappa={kappa}: {len(subs)}"
        hist[len(subs)] = hist.get(len(subs), 0) + 1
    assert sum(len(s) for s in classes.values()) == 12870, "work counter: B2"
    print(f"  B2: class law exact on all value classes; size histogram "
          f"{dict(sorted(hist.items()))}; zero bucket 70")

    # B3: metamorphic dilation invariance
    u = 3   # rotation of exponents = dilation of the domain by zeta^u
    classes_d = {}
    for Ssub in combinations(range(S16), R16):
        dS = [(e + u) % S16 for e in Ssub]
        v = tuple(e1(dS).coeffs())
        classes_d.setdefault(v, 0)
        classes_d[v] += 1
    hist_d = {}
    for v, cnt in classes_d.items():
        if any(v):
            hist_d[cnt] = hist_d.get(cnt, 0) + 1
    assert hist_d == hist, "B3 dilation invariance"
    print("  B3: class-size histogram invariant under dilation")

    # B4: store-coupled closure over the full bad set + clean controls
    pin_file("compressed/badset_s32.json.gz", "cc3ce0030f6114ab",
             min_bytes=10**5)
    _s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.dirname(
        _o.path.abspath(__file__))), "..", "suite"))
    from common import ensure
    bad = {int(p): wc for p, wc in
           json.load(open(ensure("badset_s32.json")))["primes"].items()}
    assert len(bad) == 23194, f"work counter: bad set {len(bad)}"

    def predict(wc):
        return vanish.class_size(32, 16, 0) + sum(
            c * vanish.class_size(32, 16, int(w))
            for w, c in wc.items() if int(w) % 2 == 0)

    rows = vanish.decompose_many(32, 16, sorted(bad))
    mism = sum(t != predict(bad[p]) for p, t, _ in rows)
    assert len(rows) == 23194 and mism == 0, f"B4 closure: {mism} mismatches"

    random.seed(9)
    clean = []
    while len(clean) < 100:
        p = (random.randrange(2 ** 31, 2 ** 33) | 1)
        p += (1 - p) % 32
        if vanish.is_prime(p) and p not in bad:
            clean.append(p)
    bad_clean = sum(t != 12870 for _, t, _ in
                    vanish.decompose_many(32, 16, clean))
    assert bad_clean == 0, f"B4 clean controls: {bad_clean} failures"
    print(f"  B4: closure law exact on all 23,194 bad-set primes; "
          f"100 clean controls == 12,870 (aaexact instantiated)")

    # M: mutation controls
    p0 = next(iter(bad))
    wc_bad = dict(bad[p0])
    wc_bad["2"] = int(wc_bad.get("2", 0)) + 1
    t0 = next(t for p, t, _ in rows if p == p0)
    assert predict(wc_bad) != t0, "M: corrupted kernel record not caught"
    fake_clean = sorted(bad)[0]
    t_fake = vanish.decompose_many(32, 16, [fake_clean])[0][1]
    assert t_fake != 12870, "M: bad prime passing as clean not caught"
    print("  M: mutation controls live (corrupted record and fake clean "
          "prime both rejected)")
    print("gate_prime_classlaw: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
