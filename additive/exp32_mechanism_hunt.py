"""
Experiment 32 (E1+E2+E3): find the WHY of the conditional-count law at w=12.

E1: same orbit at two primes -- do the SAME J's solve? (identity vs counting)
E2: involution test -- are the two solutions swapped by complement-in-Z or
    by the antipode j -> j+8?
E3: certificate inspection -- canonical (dilation-reduced) V(J) vectors across
    archetype primes; do they repeat?
"""
import numpy as np
from itertools import combinations, product
from collections import defaultdict
import json, vanish

half = 16

# ---------- shared dissection helpers ----------------------------------------
def w12_solutions(p, v):
    """for fixed +-1 vector v (weight 12): align embedding so v is in the
    kernel; return (Z positions, solution J-sets, V(J) tuples)."""
    G = vanish.subgroup(p, 32)
    # find embedding k (odd) with v(w^k) = 0
    for k in range(1, 32, 2):
        wk = pow(G[1], k, p)
        pows = [pow(wk, i, p) for i in range(half)]
        if sum(c * pows[i] for i, c in enumerate(v)) % p == 0:
            break
    else:
        return None
    eta = [pow(wk, 2 * j, p) for j in range(half)]
    sup = [i for i, c in enumerate(v) if c]
    T = [(pows[i] if c > 0 else p - pows[i]) for i, c in enumerate(v) if c]
    e2T = 0
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            e2T = (e2T + T[i] * T[j]) % p
    Z = [i for i, c in enumerate(v) if c == 0]
    sols, Vs = [], []
    for J in combinations(Z, 2):
        if (eta[J[0]] + eta[J[1]]) % p == e2T:
            sols.append(J)
            V = [0] * 8
            for x, c in [(2 * J[0], 2), (2 * J[1], 2)] + [(2 * a, 1) for a in sup]:
                x %= 16
                if x >= 8: V[x - 8] -= c
                else: V[x] += c
            Vs.append(tuple(V))
    return Z, sols, Vs

def canon8(t):
    """canonicalize an 8-tuple under multiplication by eta (shift w/ sign wrap)
    and global sign."""
    best = None
    cur = list(t)
    for _ in range(16):
        cur = [-cur[-1]] + cur[:-1]
        for cand in (tuple(cur), tuple(-x for x in cur)):
            if best is None or cand < best:
                best = cand
    return best

# ---------- E1: one orbit, two primes -----------------------------------------
print("=== E1: same w=12 orbit at two primes ===")
sups = list(combinations(range(16), 12))
zp = np.exp(2j * np.pi * np.outer(np.arange(16), np.arange(1, 32, 2)) / 32)
found = 0
for sup in sups:
    if found >= 3: break
    for smask in range(1 << 11):          # fix first sign +1 (global sign symmetry)
        vec = np.zeros(16, dtype=np.int64)
        vec[list(sup)] = [1] + [1 if (smask >> b) & 1 else -1 for b in range(11)]
        n = int(round(abs(np.prod(vec.astype(complex) @ zp))))
        if n <= 1: continue
        ps = [q for q in set(vanish.factor(n)) if q > 3000 and (q - 1) % 32 == 0]
        if len(ps) >= 2:
            v = tuple(int(x) for x in vec)
            res = {}
            for q in sorted(ps)[:2]:
                r = w12_solutions(q, v)
                if r: res[q] = r
            if len(res) == 2:
                (p1, (Z1, s1, V1)), (p2, (Z2, s2, V2)) = res.items()
                print(f"orbit norm {n}: primes {p1}, {p2}")
                print(f"  p={p1}: solutions {s1}")
                print(f"  p={p2}: solutions {s2}   SAME J-SETS: {set(s1)==set(s2)}")
                found += 1
                break
print()

# ---------- E2 + E3: archetype primes ------------------------------------------
print("=== E2 (involutions) + E3 (canonical certificates), archetype primes ===")
agg = json.load(open("../data/exp30_survivors.json"))
arch = [int(p) for p, a in agg.items()
        if a["hist"] == {"12": {"2": 32}}][:15]
canon_seen = defaultdict(int)
inv_comp = inv_anti = tot = 0
for p in arch:
    # find one w12 kernel class at p directly
    G = vanish.subgroup(p, 32)
    pows = [pow(G[1], i, p) for i in range(half)]
    A8 = defaultdict(list)
    for c in product((-1, 0, 1), repeat=8):
        A8[sum(ci * pows[i] for i, ci in enumerate(c)) % p].append(c)
    v = None
    for c in product((-1, 0, 1), repeat=8):
        val = sum(ci * pows[i + 8] for i, ci in enumerate(c)) % p
        for a in A8.get((p - val) % p, []):
            eps = a + c
            if sum(1 for e in eps if e) == 12:
                v = eps; break
        if v: break
    Z, sols, Vs = w12_solutions(p, v)
    if len(sols) == 2:
        tot += 1
        J1, J2 = set(sols[0]), set(sols[1])
        comp = (J1 | J2 == set(Z)) and not (J1 & J2)
        anti = J2 == {(j + 8) % 16 for j in J1}
        inv_comp += comp; inv_anti += anti
        c1, c2 = canon8(Vs[0]), canon8(Vs[1])
        canon_seen[c1] += 1; canon_seen[c2] += 1
        print(f"p={p}: Z={Z} sols={sols} complement:{comp} antipode:{anti} "
              f"V-canon same:{c1 == c2}")
print(f"\ninvolution verdicts over {tot} archetypes: complement {inv_comp}, "
      f"antipode {inv_anti}")
print(f"distinct canonical V-certificates: {len(canon_seen)}")
for cv, n in sorted(canon_seen.items(), key=lambda x: -x[1])[:6]:
    print(f"  {cv}: seen {n}x")
