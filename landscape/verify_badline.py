"""Stage 49 — the prime-field exceptional line (thm:badline, notes
sec:badline-note).

Recomputes from scratch the exact constants of the bad-line
construction at (32,15,17), gamma = 1 (the rational cell), and
grounds the membership mechanism in direct arithmetic:

  1. Shell census: #{16-subsets R of mu_32 minus {+-1}, prod R = 1}
     = 4,544,445 by exponent DP, equal to the carded stage-45
     fold-formula total (record-words-s32/shell_fold_prediction).
  2. Value-map images (meet-in-the-middle over exponent halves):
     |im A| = |im B| = 275,247 at the standard prime, so a generic
     line in the cell plane meets the type-B arrangement at exactly
     |im A| + |im B| = 550,494 distinct z (thm:badline); average
     value-map fiber 4,544,445 / 275,247 = 16.51.
  3. Prime-independence: the same image sizes at a second standard
     prime (the counts are generic, not arithmetic accidents).
  4. Membership spot check (sampled R): q_R built from
     x(T - q) = prod(x - r) is a degree <= 14 codeword; at
     lambda_a = A_R (resp. lambda_b = B_R) with the other weight
     generic it agrees with w_lambda on exactly t = 17 points, and
     at fully generic lambda on exactly t - 1 = 16 --- closeness
     appears exactly at the predicted crossings.
"""
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import vanish  # noqa: E402

P1 = 2130706433          # standard prime for s = 32 (stages 45/46)
P2 = 2013265921          # second standard prime (BabyBear)
S = 32
K = 15
T = 17
SHELL = 4544445
IMG = 275247

NONREAL = [e for e in range(S) if e not in (0, S // 2)]
HALF1 = NONREAL[:15]     # exponents 1..15
HALF2 = NONREAL[15:]     # exponents 17..31


def shell_census_dp():
    """#{16-subsets of the 30 non-real exponents, sum = 0 mod 32}."""
    dp = [[0] * S for _ in range(17)]
    dp[0][0] = 1
    for e in NONREAL:
        for j in range(15, -1, -1):
            row = dp[j]
            nxt = dp[j + 1]
            for s in range(S):
                if row[s]:
                    nxt[(s + e) % S] += row[s]
    return dp[16][0]


def mu32(p):
    dom = vanish.subgroup(p, S)
    z = dom[1]
    assert all(dom[i] == pow(z, i, p) for i in range(S))
    assert pow(z, 16, p) == p - 1
    return dom


def half_tables(p, dom, half, point):
    """For each subset of `half`, its (size, exp-sum mod 32) class
    and prod (point - zeta^e) mod p; grouped into arrays."""
    n = len(half)
    prod = np.zeros(1 << n, dtype=np.uint64)
    size = np.zeros(1 << n, dtype=np.int8)
    esum = np.zeros(1 << n, dtype=np.int8)
    prod[0] = 1
    vals = [(point - dom[e]) % p for e in half]
    for m in range(1, 1 << n):
        b = m & -m
        i = b.bit_length() - 1
        r = m ^ b
        prod[m] = (prod[r] * np.uint64(vals[i])) % np.uint64(p)
        size[m] = size[r] + 1
        esum[m] = (esum[r] + half[i]) % S
    groups = {}
    for j in range(n + 1):
        sel_j = size == j
        for s in range(S):
            g = prod[sel_j & (esum == s)]
            if len(g):
                groups[(j, s)] = g
    return groups


def image_size(p, dom, point):
    """#distinct prod_{r in R} (point - r) over admissible R, and
    the number of admissible R (meet-in-the-middle)."""
    g1 = half_tables(p, dom, HALF1, point)
    g2 = half_tables(p, dom, HALF2, point)
    pieces, total = [], 0
    pp = np.uint64(p)
    for (j, s), a in g1.items():
        b = g2.get((16 - j, (-s) % S))
        if b is None:
            continue
        outer = (a[:, None] * b[None, :]) % pp
        total += outer.size
        pieces.append(outer.ravel())
    values = np.concatenate(pieces)
    return len(np.unique(values)), total


def poly_from_roots(roots, p):
    c = [1]
    for r in roots:
        c = [(a - r * b) % p for a, b in
             zip(c + [0], [0] + c)]
    return c                     # degree-16 coeffs, low to high


def sample_admissible(rng):
    while True:
        R = rng.sample(NONREAL, 16)
        if sum(R) % S == 0:
            return R


def membership_check(p, dom, rng, trials=40):
    """Spot check of lem:base-typeB / thm:badline at gamma = 1."""
    ok = True
    for _ in range(trials):
        exps = sample_admissible(rng)
        roots = [dom[e] for e in exps]
        phi = poly_from_roots(roots, p)       # x(T - q) = prod(x-r)
        if phi[0] % p != 1:                   # product condition
            return False
        q = [(-phi[i]) % p for i in range(1, 16)]      # deg <= 14
        qe = [sum(cf * pow(x, i, p) for i, cf in enumerate(q)) % p
              for x in dom]
        A = (-sum(cf for cf in phi)) % p               # -phi(1)
        B = sum(cf * (-1) ** (i % 2) for i, cf in
                enumerate(phi)) % p                    # +phi(-1)
        we = [(pow(x, K, p) + pow(x, S - 1, p)) % p for x in dom]
        for spike_idx, lam in ((0, A), (S // 2, B)):
            w = list(we)
            w[0] = (w[0] + (lam if spike_idx == 0 else
                            rng.randrange(1, p))) % p
            w[16] = (w[16] + (lam if spike_idx == 16 else
                              rng.randrange(1, p))) % p
            agree = sum(a == b for a, b in zip(w, qe))
            ok &= (agree == T)
        w = list(we)
        w[0] = (w[0] + rng.randrange(1, p)) % p
        w[16] = (w[16] + rng.randrange(1, p)) % p
        agree = sum(a == b for a, b in zip(w, qe))
        ok &= (agree == T - 1)
    return ok


def main():
    rng = random.Random(49)

    census = shell_census_dp()
    card = json.load(open(os.path.join(
        HERE, '..', 'data', 'record-words-s32',
        'shell_fold_prediction.json')))
    ok1 = census == SHELL == card['shell_total']

    dom1 = mu32(P1)
    imA1, totA = image_size(P1, dom1, 1)
    imB1, totB = image_size(P1, dom1, P1 - 1)
    ok2 = (imA1 == imB1 == IMG and totA == totB == SHELL
           and imA1 + imB1 == 550494)

    dom2 = mu32(P2)
    imA2, _ = image_size(P2, dom2, 1)
    imB2, _ = image_size(P2, dom2, P2 - 1)
    ok3 = imA2 == imB2 == IMG

    ok4 = membership_check(P1, dom1, rng)

    checks = [
        (f"shell census (DP) = {census:,} = carded fold-formula "
         "total", ok1),
        (f"|im A| = |im B| = {imA1:,} at p = {P1}; distinct "
         f"exceptional z = {imA1 + imB1:,}; avg fiber "
         f"{census / imA1:.2f}", ok2),
        (f"image sizes reproduced at p = {P2} "
         "(prime-independent)", ok3),
        ("membership spot check: agreement 17 exactly on the two "
         "type-B lines, 16 off them (40 sampled R)", ok4),
    ]
    fails = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        fails += not ok
    print("ALL PASS" if not fails else f"{fails} FAILURES")
    return fails


if __name__ == "__main__":
    sys.exit(main())
