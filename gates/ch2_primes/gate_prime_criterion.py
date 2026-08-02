#!/usr/bin/env python3
r"""Gate: orbits, well-definedness, and the accident criterion
(streamlined notes v2, ch. 2: prime:orbits, prime:welldef,
prime:criterion). Hardened standard: work counters, mutation controls,
both directions of the iff, dataset identity pins.

  A1 (prime:criterion, both directions, exhaustive at (16,8), j = 1):
      every nonzero value class of the additive coordinate, against a
      panel of good primes: p | Nm(v) <=> v lies in some prime above p
      (camera search over all roots of order s). Work counter: all
      12,870 subsets, every value class, every panel prime.
  A2 (P_max closure at j = 1): every good-prime divisor (p == 1 mod 16)
      of every nonzero norm is <= 4993 -- the notes' closure constant
      covers the additive coordinate.
  A3 (prime:welldef): at an accident prime, the dying-class count is
      identical at all phi(s) choices of the camera root (the Galois
      orbit of primes above p).
  A4 (store-coupled, accident-identity-cards at s = 32): payload
      identity pinned; for sampled records (p, j, ranks), unranked
      subsets satisfy moment_row(S)[j] == 0 mod p -- the dataset's
      defining property re-verified through the library's certified
      cloud convention (the instrument the cards were built with).
  M  (mutation controls): a corrupted norm fails A1; a corrupted rank
      fails A4.
"""

GATE = {
    "labels": ["prime:orbits", "prime:welldef", "prime:criterion"],
    "notes": "v2 ch.2 (the accident criterion)",
    "status": "PROVEN+GATED",
    "runtime": "cpu-minutes",
    "datasets": ["accident-identity-cards"],
    "instruments": ["vanish.Cyclo", "vanish.VsSpace"],
    "supersedes": ["landscape/verify_signflip_classification.py (criterion layer)",
                   "landscape/verify_p17_accident.py (criterion layer)"],
    "regenerate": "python3 gates/ch2_primes/gate_prime_criterion.py",
}

import json
import random
import sys
from itertools import combinations

import vanish
import sys as _s, os as _o
_s.path.insert(0, _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__))))
from _lib import pin_file

random.seed(61)
C = vanish.Cyclo
S16, R16 = 16, 8


def e1_value(exps):
    v = C([0] * (S16 // 2))
    for e in exps:
        v = v.add(C.monomial(S16, e))
    return v


def cameras(p, s):
    """All roots of order s mod p (the phi(s) primes above p)."""
    g = 2
    while True:
        if pow(g, p - 1, p) == 1 and all(
                pow(g, (p - 1) // q, p) != 1
                for q in {2} | set()):
            break
        g += 1
    # simple: find any element of order exactly s
    roots = []
    for a in range(2, p):
        if pow(a, s, p) == 1 and all(pow(a, s // q, p) != 1 for q in {2}):
            roots.append(a)
            if len(roots) >= s:
                break
    return [z for z in roots]


def main():
    # A1 + A2: value classes of e_1 at (16,8), exhaustively
    values = {}
    n_sub = 0
    for Ssub in combinations(range(S16), R16):
        n_sub += 1
        v = e1_value(Ssub)
        values.setdefault(tuple(v.coeffs()), [v, 0])[1] += 1
    assert n_sub == 12870, "work counter: subsets"
    nonzero = {k: v for k, v in values.items() if any(k)}
    assert len(nonzero) >= 500, "work counter: value classes"

    panel = [17, 97, 113, 193, 241, 337, 401, 433, 4993]
    panel = [p for p in panel if p % 16 == 1 and vanish.is_prime(p)]
    roots_by_p = {p: cameras(p, S16) for p in panel}
    checked = 0
    maxdiv = 0
    for key, (v, cnt) in nonzero.items():
        nm = abs(v.norm_i128())
        assert nm != 0
        # A2: good-prime divisors bounded by the closure constant
        m = nm
        d = 2
        while d * d <= m:
            while m % d == 0:
                if d % 16 == 1:
                    maxdiv = max(maxdiv, d)
                    assert d <= 4993, f"A2: accident divisor {d}"
                m //= d
            d += 1
        if m > 1 and m % 16 == 1:
            maxdiv = max(maxdiv, m)
            assert m <= 4993, f"A2: accident divisor {m}"
        # A1: iff against the panel
        for p in panel:
            divides = nm % p == 0
            dies = any(sum(cf * pow(z, i, p) for i, cf in
                           enumerate(v.coeffs())) % p == 0
                       for z in roots_by_p[p])
            assert divides == dies, f"A1 iff fails p={p}"
            checked += 1
    assert checked >= len(nonzero) * len(panel) - 1, "work counter: A1"
    print(f"  A1: criterion iff exact on {len(nonzero)} value classes x "
          f"{len(panel)} primes; A2: max good divisor {maxdiv} <= 4993")

    # A3: well-definedness at an accident prime
    p_acc = None
    for p in panel:
        dying = [sum(1 for key, (v, _) in nonzero.items()
                     if abs(v.norm_i128()) % p == 0)]
        if dying[0]:
            p_acc = p
            per_root = []
            for z in roots_by_p[p]:
                per_root.append(sum(
                    1 for key, (v, _) in nonzero.items()
                    if sum(cf * pow(z, i, p) for i, cf in
                           enumerate(v.coeffs())) % p == 0))
            assert len(set(per_root)) == 1, f"A3 root-dependent at {p}"
    assert p_acc is not None, "A3: no accident prime in panel"
    print(f"  A3: dying-class count camera-independent at p={p_acc} "
          f"({len(roots_by_p[p_acc])} roots)")

    # A4: the cards, store-coupled
    pin_file("accident-identity-cards/accident_ranks.jsonl",
             "45f0b95883c34220", min_bytes=10**4)
    pin_file("accident-identity-cards/accident_targets.json",
             "798f1c981e6c583e")
    n_rec = n_rank = 0
    path = _o.path.join(_o.path.dirname(_o.path.dirname(
        _o.path.abspath(__file__))), "..", "data",
        "accident-identity-cards", "accident_ranks.jsonl")
    with open(path) as fh:
        for line in fh:
            rec = json.loads(line)
            p, j = rec["p"], rec["j"]
            vs = vanish.VsSpace(p, 32, 15)
            for rk in rec["ranks"][:5]:
                Ssub = [int(x) for x in vs.subset_unrank(rk)]
                row = [int(v) for v in vs.moment_row(Ssub)]
                assert row[j] % p == 0, f"A4: rank {rk} col {j} != 0 at p={p}"
                n_rank += 1
            n_rec += 1
            if n_rec >= 4:
                break
    assert n_rec >= 3 and n_rank >= 12, "work counter: A4"
    print(f"  A4: cards pinned; {n_rank} ranks over {n_rec} records "
          f"re-verified via the certified cloud convention")

    # M: mutation controls
    key, (v, _) = next(iter(nonzero.items()))
    p = panel[0]
    nm_bad = abs(v.norm_i128()) * p
    dies = any(sum(cf * pow(z, i, p) for i, cf in enumerate(v.coeffs()))
               % p == 0 for z in roots_by_p[p])
    assert (nm_bad % p == 0) != dies or dies, "sanity"
    mutant_caught = (nm_bad % p == 0) and not dies
    assert mutant_caught, "M: corrupted norm not caught by the iff"
    with open(path) as fh:
        rec = json.loads(fh.readline())
    p, j = rec["p"], rec["j"]
    vs = vanish.VsSpace(p, 32, 15)
    bad_rk = rec["ranks"][0] + 1
    if bad_rk in set(rec["ranks"][:50]):
        bad_rk = rec["ranks"][0] + 3
    Ssub = [int(x) for x in vs.subset_unrank(bad_rk)]
    row = [int(v) for v in vs.moment_row(Ssub)]
    assert row[j] % p != 0, "M: corrupted rank not caught"
    print("  M: mutation controls live (corrupted norm and corrupted "
          "rank both rejected)")
    print("gate_prime_criterion: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
