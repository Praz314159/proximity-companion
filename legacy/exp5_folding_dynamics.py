"""
Experiment 5 (Route 3 opener): folding dynamics of a constructed bad list.

Setup: the Corollary C.6 word f(x) = x^{rm} over L (|L| = 64, p = 193, s = 16, m = 4,
r = 8, k = 29) with its list of C(16,8) = 12870 codewords u_S = V_S(x^m) - f, all at
distance exactly 1/2 (agreement on the 32 points folding into S).

We apply the standard FRI fold repeatedly:
    g'(y) = (g(x) + g(-x))/2 + gamma * (g(x) - g(-x))/(2x),   y = x^2,
which maps deg<k words to deg<ceil(k/2) words on the squared (half-size) domain,
and track how many of the 12870 codewords remain within distance 1/2 of the folded f.

Hypothesis H5 (ladder = folding fixed points): survivor counts walk down the ladder:
  domain 64, 32, 16 : all 12870 survive (words are functions of x^4; the first two
                      folds are structure-preserving, and at domain 16 the list is the
                      q=0 rung C(16,8))
  domain 8          : exactly the antipodal-pair sets survive -> C(8,4) = 70
  domain 4          : C(4,2) = 6
  domain 2          : C(2,1) = 2
for generic gamma. Additionally, at the 16->8 fold we sweep ALL gamma in F_p and
report the survivor-count distribution (the empirical 'correlated agreement error'
landscape of this word).
"""

import random
import sys
from itertools import combinations
from math import comb

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from useful_families import subgroup

random.seed(1)
p, n, s, m, r = 193, 64, 16, 4, 8
inv2 = pow(2, p - 2, p)

L = subgroup(p, n)
G = sorted(set(pow(x, m, p) for x in L))


def vanishing_evals(S, dom):
    """Evaluations over dom of prod (Y - a) for a in S."""
    out = []
    for y in dom:
        v = 1
        for a in S:
            v = v * (y - a) % p
        out.append(v)
    return out


def fold(word, dom, gamma):
    """One FRI fold: returns (word', dom')."""
    idx = {x: i for i, x in enumerate(dom)}
    dom2, w2 = [], []
    seen = set()
    for x in dom:
        if x in seen:
            continue
        xm = (p - x) % p
        seen.update((x, xm))
        ge, go = word[idx[x]], word[idx[xm]]
        even = (ge + go) * inv2 % p
        odd = (ge - go) * inv2 % p * pow(x, p - 2, p) % p
        dom2.append(x * x % p)
        w2.append((even + gamma * odd) % p)
    return w2, dom2


def dist(a, b):
    return sum(1 for x, y in zip(a, b) if x != y) / len(a)


# build f and the full list over L
fw = [pow(x, r * m, p) for x in L]
subsets = list(combinations(G, r))
words = []
for S in subsets:
    VS = vanishing_evals(S, [pow(x, m, p) for x in L])
    # the list codeword is c_S = f - V_S(x^m): agrees with f exactly on fibers of S
    words.append([(fv - v) % p for v, fv in zip(VS, fw)])

print(f"level 0: domain 64, survivors (dist<=1/2): "
      f"{sum(1 for w in words if dist(w, fw) <= 0.5)} / {comb(16, 8)}")

# fold down, generic (random) gamma at each level
def antipodal_pairs_count(S):
    st = set(S)
    return sum(1 for a in S if (p - a) % p in st) // 2

dom = L[:]
cur_f, cur_words = fw, words
level_pred = {32: 12870, 16: 12870, 8: 70, 4: 6, 2: 2}
for _ in range(5):
    gamma = random.randrange(p)
    cur_f, dom2 = fold(cur_f, dom, gamma)
    cur_words = [fold(wv, dom, gamma)[0] for wv in cur_words]
    dom = dom2
    surv = [i for i, wv in enumerate(cur_words) if dist(wv, cur_f) <= 0.5]
    distinct = len(set(tuple(cur_words[i]) for i in surv))
    # are survivors exactly the "sufficiently pair-structured" sets?
    full_pair_sets = sum(1 for i in surv if antipodal_pairs_count(subsets[i]) == r // 2)
    print(f"after fold -> domain {len(dom)}: survivors={len(surv)} "
          f"(predicted {level_pred[len(dom)]}), distinct folded words={distinct}, "
          f"survivors that are full pair-unions={full_pair_sets}")

# ---- gamma sweep at the critical 16 -> 8 fold --------------------------------
print("\ngamma sweep at the 16->8 fold (starting from the domain-16 level):")
dom = L[:]
cur_f, cur_words = fw, words
for _ in range(2):  # two structure-preserving folds down to domain 16
    gamma = random.randrange(p)
    cur_f, dom2 = fold(cur_f, dom, gamma)
    cur_words = [fold(wv, dom, gamma)[0] for wv in cur_words]
    dom = dom2

from collections import Counter
hist = Counter()
worst = (0, None)
for gamma in range(p):
    f3, dom3 = fold(cur_f, dom, gamma)
    cnt = 0
    for wv in cur_words:
        w3, _ = fold(wv, dom, gamma)
        if dist(w3, f3) <= 0.5:
            cnt += 1
    hist[cnt] += 1
    if cnt > worst[0]:
        worst = (cnt, gamma)
print("survivor-count -> #gammas:", dict(sorted(hist.items())))
print(f"worst gamma: {worst[1]} with {worst[0]} survivors "
      f"(baseline C(8,4) = {comb(8, 4)})")
