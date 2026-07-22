"""
Experiment 31: verify the conditional-count lemma formula against exp30.

Lemma (to write into the notes): for a kernel class eps (weight w, m=(16-w)/2
pair slots), let v = the Z[zeta_32] power-basis representation of e2(T(eps)).
Structural solutions J of  sum_{j in J} zeta^{2j} = e2(T)  exist iff v is
supported on even basis positions with coefficients in {-1,0,1}; each even
basis position b with v_b = +1 forces j = b/2 in J (and excludes b/2+8),
v_b = -1 forces j = b/2+8, and each available zero-pair {b/2, b/2+8} in Z(eps)
is free; hence cnt_struct(eps) = C(#free pairs, (m - #forced)/2).
Check: per-class prediction == exp30 measurement for every class at every
survivor (deviations = second-order accidents, to be reported).
"""
import json
from itertools import product
from collections import defaultdict
import vanish
from math import comb

half = 16
agg = json.load(open("../data/exp30_survivors.json"))

def basis_add(vec, expo, coef):
    e = expo % 32
    if e >= 16:
        vec[e - 16] -= coef
    else:
        vec[e] += coef

def predict(eps):
    """structural conditional count for class eps (char-0, no p involved)."""
    w = sum(1 for e in eps if e)
    m = (16 - w) // 2
    sup = [i for i, e in enumerate(eps) if e]
    # v = e2(T) in the power basis; T elements are sgn * zeta^i
    v = [0] * 16
    for a in range(len(sup)):
        for b in range(a + 1, len(sup)):
            basis_add(v, sup[a] + sup[b], eps[sup[a]] * eps[sup[b]])
    if any(v[b] and b % 2 for b in range(16)) or any(abs(c) > 1 for c in v):
        return 0
    Z = set(i for i, e in enumerate(eps) if e == 0)
    forced = 0
    used = set()
    for b in range(0, 16, 2):
        if v[b] == 1:
            if b // 2 not in Z:
                return 0
            forced += 1; used.update({b // 2, b // 2 + 8})
        elif v[b] == -1:
            if b // 2 + 8 not in Z:
                return 0
            forced += 1; used.update({b // 2, b // 2 + 8})
    free = sum(1 for j in range(8)
               if j not in used and j in Z and j + 8 in Z)
    rem = m - forced
    if rem < 0 or rem % 2:
        return 0
    return comb(free, rem // 2)

mismatch = 0
for p_str in list(agg)[:139]:
    p = int(p_str)
    G = vanish.subgroup(p, 32)
    pows = [pow(G[1], i, p) for i in range(half)]
    A8 = defaultdict(list)
    for c in product((-1, 0, 1), repeat=8):
        A8[sum(ci * pows[i] for i, ci in enumerate(c)) % p].append(c)
    measured = {tuple(sorted((int(w), int(c)) for w, h in agg[p_str]["hist"].items()
                             for c, n in h.items() for _ in range(n)))}
    pred_hist = defaultdict(lambda: defaultdict(int))
    for c in product((-1, 0, 1), repeat=8):
        vv = sum(ci * pows[i + 8] for i, ci in enumerate(c)) % p
        for a in A8.get((p - vv) % p, []):
            eps = a + c
            w = sum(1 for e in eps if e)
            if w == 0 or w % 2:
                continue
            pc = predict(eps)
            if pc:
                pred_hist[w][pc] += 1
    meas_hist = {int(w): {int(c): n for c, n in h.items()}
                 for w, h in agg[p_str]["hist"].items()}
    if {w: dict(h) for w, h in pred_hist.items()} != meas_hist:
        mismatch += 1
        print(f"p={p}: predicted {dict(pred_hist)} vs measured {meas_hist}")
print(f"lemma formula vs exp30: {139 - mismatch}/139 primes match exactly")
# sanity: the zero class gives the structural term
print("zero-class prediction:", predict(tuple([0]*16)), "(must be 70)")
