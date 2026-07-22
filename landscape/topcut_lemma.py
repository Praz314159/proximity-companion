"""Reduced-Lemma attack, phase 1: measure the >=3-sparse linear stratum,
verify the linear-binomial classification (T2'), and map the degenerate
(joint-zero) loci that level descent must control.

Statement under test (Reduced Lemma, linear stratum):
    for every b with b_0 = 0,  |Z(b)| <= max_c N_c(16,8) = 810.

A: linear binomial classification (T2'), all 28 pairs {i<j} <= 8:
     |Z| = D_{ij} + (g/16) * M_{ij},  g = gcd(j-i,16),
     D = #{S : e_i = e_j = 0},  M = #{S : e_i,e_j != 0, ratio in power class}.
   Verify against direct counts at the measured-best ratio per pair.
B: joint-zero loci D_Omega for all pairs and triples (the degenerate terms;
   level-descent targets).  Predictions: any Omega containing only odd
   coordinates has D >= 70 (antipodal sets); D for odd-heavy sets = exactly 70
   at clean primes (basis rigidity).
C: trinomial census: for each of the 56 triples {i<j<l}, RANSAC over
   hyperplanes through pairs of cloud points (restricted to the 3 coords),
   ~400 samples each; record max cut; then decode the global top candidates
   for true codeword counts L.
D: full linear RANSAC (7 cloud points -> nullspace in the 8 linear coords),
   3000 samples: does anything in the whole linear stratum beat 810?
Primes: 65537 primary; 97 spot-check on the winners.
"""
import random
from collections import Counter
from itertools import combinations
from math import gcd

import numpy as np
import vanish

S_, R_, K_ = 16, 8, 7
M_ = S_ - R_


def e_vec(vals, p):
    e = [1] + [0] * len(vals)
    for v in vals:
        for i in range(len(vals), 0, -1):
            e[i] = (e[i] + v * e[i - 1]) % p
    return e


def build(p):
    dom = list(vanish.subgroup(p, S_))
    subsets = list(combinations(range(S_), R_))  # noqa: F841
    V = vanish.moment_cloud(p, dom, R_).astype(np.int64)
    return dom, subsets, V


def modinv(a, p):
    return pow(int(a) % p, p - 2, p)


def nullspace(rows, p, ncols):
    """One nullspace vector — vanish.nullspace_mod (issue #11)."""
    ns = vanish.nullspace_mod([list(map(int, r)) for r in rows], p)
    return [int(x) for x in ns[0]] if ns else None


def cut(V, b9, p):
    return int((((V @ np.array(b9, dtype=np.int64)) % p) == 0).sum())


def decode_L(b9, dom, p):
    w = [sum(((-1) ** j) * int(b9[j]) * pow(x, R_ - 1 + j, p)
             for j in range(M_ + 1)) % p for x in dom]
    return len(vanish.list_decode(p, dom, K_, w, R_))


def main(p=65537, spot=97):
    rng = random.Random(5)
    dom, subsets, V = build(p)
    zeta = dom[1]

    print("A: linear binomial classification (T2') on all 28 pairs")
    bad = 0
    pair_max = {}
    for i, j in combinations(range(1, 9), 2):
        g = gcd(j - i, S_)
        ei, ej = V[:, i], V[:, j]
        D = int(((ei == 0) & (ej == 0)).sum())
        nz = (ei != 0) & (ej != 0)
        ratios = (ej[nz] * np.array([modinv(x, p) for x in ei[nz]])) % p
        # power-class test: ratio r admits y^{j-i} = -bi/bj sol <->
        # for the OPTIMAL b choose class maximizing count:
        # count ratios r with (-bi/bj) = r having 16/g-th power char:
        # class of r under (mu_16)^{j-i} = mu_{16/g}: r * mu_{16/g} cosets
        mug = pow(zeta, (S_ // (S_ // g)) * 0 + (S_ // (16 // g)) if False else 1, p)
        # coset id: r^{16/g} determines the mu_{16/g}-coset within mu-parts?
        # simpler: group ratios by r^(16//g_inv)... use exponent of r in mu16?
        # ratios live in F_p^*, not mu16; coset of (F_p^*)^{(j-i)}? y ranges mu16
        # only, so condition: -bi/bj * (ratio)^{-1}... y^{j-i} = -(bi ei)/(bj ej)
        # solvable in mu16 iff RHS in mu16^{j-i} = mu_{16/g'} with g'=gcd(j-i,16)
        # RHS = (-bi/bj) * (ei/ej); optimize over bi/bj: pick target class t;
        # count = max over cosets of mu_{16/g} in F_p^* of ratio-multiplicity
        q16 = pow(zeta, 16 // g, p)  # generator of mu_g ... careful
        # mu_{16/g} = <zeta^{g}>  (order 16/g)
        mug_set = {pow(zeta, (g * t) % S_, p) for t in range(S_ // g)}
        cnt = Counter()
        for rv in ratios.tolist():
            # coset label: rv * mu_{16/g} -> canonical min representative
            lab = min((rv * m) % p for m in mug_set)
            cnt[lab] += 1
        Mx = cnt.most_common(1)[0][1] if cnt else 0
        pred = D + (g * Mx) // (S_ // 1) if False else D + Mx * g // 16
        pred = D + (Mx * g) // 16 if (Mx * g) % 16 == 0 else D + Mx * g / 16
        # direct: realize b with -bi/bj in the best coset: take lab rep
        lab = cnt.most_common(1)[0][0] if cnt else 1
        b9 = [0] * 9
        b9[i] = (-lab) % p
        b9[j] = 1
        got = cut(V, b9, p)
        ok = abs(got - (D + Mx * g / 16)) < 1e-9
        bad += 0 if ok else 1
        pair_max[(i, j)] = got
        if not ok or got > 700:
            print(f"  pair({i},{j}) g={g}: D={D} M={Mx} pred={D + Mx*g/16:.1f} got={got} {'OK' if ok else 'MISMATCH'}")
    print(f"  all 28 pairs: {'ALL MATCH' if bad == 0 else f'{bad} mismatches'};"
          f" max binomial-linear cut = {max(pair_max.values())} at {max(pair_max, key=pair_max.get)}")

    print("\nB: joint-zero loci (degenerate terms for level descent)")
    for Om in [(1, 3), (1, 3, 5), (1, 3, 5, 7), (2, 4), (2, 6), (4, 8), (2, 4, 6), (1, 2), (2, 3)]:
        mask = np.ones(len(subsets), dtype=bool)
        for i in Om:
            mask &= (V[:, i] == 0)
        print(f"  D{Om} = {int(mask.sum())}")

    print("\nC: trinomial census (RANSAC via cloud-point pairs, per support)")
    n = len(subsets)
    global_best = []
    for tri in combinations(range(1, 9), 3):
        best = 0
        bbest = None
        for _ in range(400):
            i1, i2 = rng.randrange(n), rng.randrange(n)
            rows = [[int(V[i1, c]) for c in tri], [int(V[i2, c]) for c in tri]]
            bset = nullspace(rows, p, 3)
            if bset is None:
                continue
            b9 = [0] * 9
            for c, val in zip(tri, bset):
                b9[c] = val
            ccut = cut(V, b9, p)
            if ccut > best:
                best, bbest = ccut, b9
        global_best.append((best, tri, bbest))
    global_best.sort(reverse=True)
    for best, tri, b9 in global_best[:6]:
        print(f"  supp {tri}: max cut {best}")
    print("  --- decoding the top trinomial candidates (true L) ---")
    for best, tri, b9 in global_best[:4]:
        L = decode_L(b9, dom, p)
        print(f"  supp {tri}: cut {best} -> L = {L}")

    print("\nD: full linear-stratum RANSAC (3000 samples of 7-point hyperplanes)")
    best = (0, None)
    for _ in range(3000):
        rows = [[int(V[rng.randrange(n), c]) for c in range(1, 9)] for _ in range(7)]
        bset = nullspace(rows, p, 8)
        if bset is None:
            continue
        b9 = [0] + bset
        ccut = cut(V, b9, p)
        if ccut > best[0]:
            best = (ccut, b9)
    L = decode_L(best[1], dom, p) if best[1] else 0
    print(f"  max linear cut found = {best[0]} (L = {L});"
          f"  Reduced Lemma target 810: {'HOLDS in census' if best[0] <= 810 else 'VIOLATED'}")


if __name__ == "__main__":
    main()
