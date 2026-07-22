"""FULL trinomial certification at small primes (exhaustive over ALL lines).

Theorem being certified, per prime p and per support {i<j<l} <= 8:

    max over ALL trinomial words b (projective (gamma:alpha:beta), i.e.
    gamma*e_i + alpha*e_j + beta*e_l = 0)  of  |Z(b)|   <=   810 .

Exhaustive decomposition per word (no sampling anywhere):
    |Z(b)| = [nondegenerate: line mass in the ratio plane (u,v) =
              (e_j/e_i, e_l/e_i)]
           + [stratum e_i=0: binomial count via ratio e_l/e_j]
           + [stratum e_j=0: binomial count via ratio e_l/e_i]
           + [stratum e_l=0: binomial count via ratio e_j/e_i]
           + [joint-zero locus D_{ijl}]  (its P_S == 0, always on the cut).
All lines (slope a, intercept c) with beta = -1 cover every b with beta != 0;
beta = 0 words are the (i,j)-binomials, certified by T2' (checked again here).

KEY LEMMA (upper-bound transfer): reduction mod a good prime can only merge
cloud points and grow cut masses (every char-0 incidence survives), and any
characteristic-0 word may be taken over Q(zeta) and scaled P-primitively.
Hence the exhaustive mod-p maximum is an upper bound for the char-0 maximum;
min over several primes tightens it, and each run is exact at its own prime.

Primes: 257 (clean), 113 (accident), 97 (worst accident).
"""
import json
from itertools import combinations

import numpy as np
import vanish

S_, R_ = 16, 8


def e_vec(vals, p):
    e = [1] + [0] * len(vals)
    for v in vals:
        for i in range(len(vals), 0, -1):
            e[i] = (e[i] + v * e[i - 1]) % p
    return e


def build(p):
    dom = list(vanish.subgroup(p, S_))
    subsets = list(combinations(range(S_), R_))
    V = np.zeros((len(subsets), 9), dtype=np.int64)
    for i, S in enumerate(subsets):
        V[i] = e_vec([dom[j] for j in range(S_) if j not in S], p)
    return V


def ratio_bincount(num, den, p, mask):
    """bincount of num/den over mask (den != 0 assumed inside mask)."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return np.zeros(p, dtype=np.int64)
    inv = np.array([pow(int(x), p - 2, p) for x in den[idx]], dtype=np.int64)
    r = (num[idx] * inv) % p
    return np.bincount(r, minlength=p)


def certify(p):
    V = build(p)
    inv_cache = {}
    results = {}
    gmax = (0, None, None)
    for tri in combinations(range(1, 9), 3):
        i, j, l = tri
        ei, ej, el = V[:, i], V[:, j], V[:, l]
        nz_i, nz_j, nz_l = ei != 0, ej != 0, el != 0
        nd = nz_i & nz_j & nz_l
        D = int((~nz_i & ~nz_j & ~nz_l).sum())
        # strata (exactly-one-zero handled by the ratio bincounts below;
        # two-zeros-of-three: P_S reduces to a monomial term -> on cut iff
        # remaining coeff (nonzero for genuine trinomials) times e = 0: no)
        # stratum e_i = 0 (e_j != 0): count of e_l/e_j == a
        s_i = ratio_bincount(el, ej, p, ~nz_i & nz_j)
        # e_i = 0, e_j = 0, e_l != 0: condition -e_l = 0 -> never
        # stratum e_j = 0 (e_i != 0): e_l/e_i == c
        s_j = ratio_bincount(el, ei, p, ~nz_j & nz_i)
        # stratum e_l = 0 (e_i != 0 AND e_j != 0; the e_j = 0 sub-stratum is
        # owned by s_j at c = 0 — excluding it here kills the double count):
        # e_j/e_i == -c/a  (a != 0)
        s_l = ratio_bincount(ej, ei, p, ~nz_l & nz_i & nz_j)
        # two-zero strata with third nonzero: contribute only to binomial/
        # monomial words, not to genuine (all-coeff-nonzero) trinomials;
        # they ARE included in the binomial (T2') certification.
        # ratio plane on nd:
        idx = np.where(nd)[0]
        invi = np.array([pow(int(x), p - 2, p) for x in ei[idx]], dtype=np.int64)
        u = (ej[idx] * invi) % p
        v = (el[idx] * invi) % p
        best = (0, None)
        neg = (p - 1)
        for a in range(p):
            keys = (v - a * u) % p
            mass = np.bincount(keys, minlength=p)          # mass_a[c]
            tot = mass + s_i[a] + s_j + D                   # + s_l lookup
            if a != 0:
                ainv = pow(a, p - 2, p)
                # s_l term: e_j/e_i == -c/a  -> index (-c * ainv) mod p
                cidx = (np.arange(p) * (p - ainv)) % p
                tot = tot + s_l[cidx]
            else:
                # a = 0: condition on e_l=0 stratum: c*e_i = 0 -> only c=0
                tot = tot.copy()
                tot[0] += int((~nz_l & nz_i).sum()) * 0 + int((~nz_l).sum() - D) * 0
                # c=0, a=0 word is the monomial e_l: not a trinomial; skip
            m = int(tot.max())
            if m > best[0]:
                best = (m, (a, int(tot.argmax())))
        # vertical lines (beta = 0) = (i,j)-binomials: T2' bound re-check
        # ratio e_j/e_i fibers + D_ij
        rb = ratio_bincount(ej, ei, p, nz_i)
        D_ij = int((~nz_i & ~nz_j).sum())
        vert = int(rb.max()) + D_ij
        results[tri] = dict(max_full=best[0], arg=best[1], vertical=vert, D=D)
        cand = max(best[0], vert)
        if cand > gmax[0]:
            gmax = (cand, tri, best[1])
    print(f"p = {p}: GLOBAL exhaustive trinomial max = {gmax[0]} at supp {gmax[1]}"
          f"  ({'<= 810 CERTIFIED' if gmax[0] <= 810 else 'EXCEEDS 810'})")
    top = sorted(results.items(), key=lambda kv: -max(kv[1]['max_full'], kv[1]['vertical']))[:5]
    for tri, r in top:
        print(f"    supp {tri}: full-line max {r['max_full']}, binomial max {r['vertical']}, D={r['D']}")
    return gmax[0], {str(k): v for k, v in results.items()}


if __name__ == "__main__":
    out = {}
    for p in (257, 113, 97):
        m, res = certify(p)
        out[p] = dict(max=m)
    charzero = min(v["max"] for v in out.values())
    print(f"\nchar-0 certified upper bound (min over primes) = {charzero}"
          f"  -> Reduced Lemma (trinomial stratum, char 0): "
          f"{'PROVEN <= 810' if charzero <= 810 else 'OPEN'}")
    with open("topcut_certify.json", "w") as f:
        json.dump(out, f, indent=1)
