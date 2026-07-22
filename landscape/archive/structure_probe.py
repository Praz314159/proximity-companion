"""Unbiased structure discovery on the s=16 extremizer: throw a suite of
neutral structural tests at the 800-codeword max-list word and at a bucket
(contrast). Look for ANY frozen/low-dim/structured signal, not just e1."""
import vanish, math
from collections import Counter
from itertools import combinations
P, S = 65537, 16
DOM = list(vanish.subgroup(P, S))

def ent(vals):
    c = Counter(vals); n = len(vals)
    return -sum((v/n)*math.log2(v/n) for v in c.values()) if n else 0.0

def esym(A, upto):  # elementary symmetric e_1..e_upto of a set A (mod P)
    e = [1] + [0]*upto
    for a in A:
        for j in range(min(upto, len(e)-1), 0, -1):
            e[j] = (e[j] + a*e[j-1]) % P
    return e[1:upto+1]

def psum(A, upto):  # power sums p_1..p_upto
    return [sum(pow(a, j, P) for a in A) % P for j in range(1, upto+1)]

def rank_modp(rows):  # rank over F_p of a list of vectors
    M = [list(r) for r in rows]; R = len(M); C = len(M[0]) if R else 0; rk = 0
    for col in range(C):
        piv = next((r for r in range(rk, R) if M[r][col] % P), None)
        if piv is None: continue
        M[rk], M[piv] = M[piv], M[rk]
        inv = pow(M[rk][col], P-2, P); M[rk] = [(v*inv) % P for v in M[rk]]
        for r in range(R):
            if r != rk and M[r][col] % P:
                f = M[r][col]; M[r] = [(a-f*b) % P for a, b in zip(M[r], M[rk])]
        rk += 1
        if rk == R: break
    return rk

def probe(name, center, members, k):
    L = len(members)
    sets = [[DOM[i] for i in range(S) if members[j][i] == center[i]] for j in range(L)]
    print(f"\n=== {name}: L={L}, k={k} ===")
    print(f"agreement-size dist: {dict(sorted(Counter(len(a) for a in sets).items()))}")
    UP = 6
    for i in range(UP):
        col = [esym(a, UP)[i] for a in sets]
        print(f"  e_{i+1}: entropy={ent(col):.2f}  distinct={len(set(col))}  maxfrac={max(Counter(col).values())/L:.2f}")
    for j in range(3):
        col = [psum(a, 3)[j] for a in sets]
        print(f"  p_{j+1}(powsum): entropy={ent(col):.2f}  distinct={len(set(col))}")
    # affine rank of the codewords in the code (dim <= k): low = hidden subspace
    diffs = [[(members[i][c] - members[0][c]) % P for c in range(S)] for i in range(1, L)]
    print(f"  AFFINE RANK of codewords: {rank_modp(diffs)}  (of k={k}; full = no linear structure)")
    # domain occupancy: uniformity of which points appear in agreement sets
    occ = Counter(x for a in sets for x in a)
    occv = [occ.get(x, 0) for x in DOM]
    print(f"  domain occupancy: min={min(occv)} max={max(occv)} (uniform if flat)")
    # pairwise agreement-set intersections (sample)
    import random
    pr = [len(set(sets[i]) & set(sets[j])) for i, j in [(random.randrange(L), random.randrange(L)) for _ in range(400)]]
    print(f"  pairwise |A_i ∩ A_j|: {dict(sorted(Counter(pr).items()))}")

if __name__ == "__main__":
    # the extremizer (k=7, t=8, seed 0 -> ~800)
    c, m, _ = vanish.optimize_pencil(P, DOM, 7, 8, 5, 200, 0)
    probe("EXTREMIZER (entropy-typical?)", c, m, 7)
    # contrast: a clean bucket, the C.5 word f = x^8 at k=7, t=8 -> 70
    f = [pow(x, 8, P) for x in DOM]
    bm = vanish.list_decode(P, DOM, 7, f, 8)
    probe("BUCKET (contrast)", f, bm, 7)
