"""
Experiment 7 (diagnostic): does the folding collapse happen by EXIT or by MERGE?

At the first 'real' fold (domain 16 -> 8) the constructed list drops from 12870
distinct close codewords to 70. Two candidate mechanisms:
  EXIT : a codeword's folded image leaves the distance-<=1/2 ball around folded f.
  MERGE: distinct close codewords fold to the SAME image (governed by the merge-form
         d = (x - gamma) * d_o(x^2), exp-notes point 3).

We fold all 12870 once (16 -> 8) and decompose:
  - distinct_images_total   (over all 12870, before the closeness filter)
  - codewords_close, distinct_images_close
  EXIT-dominated  <=> distinct_images_total is large (~12870): images stay distinct
                      but fly out of the ball; few stay close.
  MERGE-dominated <=> distinct_images_total is small: everything stays close and
                      collapses by coincidence of images.

Also test the structural prediction: a codeword stays close iff its agreement set S
contains >= 4 full antipodal pairs (= is the antipodal family, since |S| = 8), i.e.
the survival is a PAIRED-AGREEMENT / distance phenomenon, not a merge phenomenon.
"""

import random
import sys
from itertools import combinations
from collections import Counter
from math import comb

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from useful_families import subgroup

random.seed(1)
p, n, s, m, r = 193, 64, 16, 4, 8
inv2 = pow(2, p - 2, p)
L = subgroup(p, n)
G = sorted(set(pow(x, m, p) for x in L))


def fold(word, dom, gamma):
    idx = {x: i for i, x in enumerate(dom)}
    dom2, w2, seen = [], [], set()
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


fw = [pow(x, r * m, p) for x in L]
subsets = list(combinations(G, r))
words = []
for S in subsets:
    Sset = set(S)
    Vrow = []
    for x in L:
        xm = pow(x, m, p)
        v = 1
        for a in S:
            v = v * (xm - a) % p
        Vrow.append(v)
    words.append([(fv - v) % p for v, fv in zip(Vrow, fw)])

# two structure-preserving folds: domain 64 -> 32 -> 16
dom, cf, cw = L[:], fw, words
for _ in range(2):
    g = random.randrange(p)
    cf, dom2 = fold(cf, dom, g)
    cw = [fold(w, dom, g)[0] for w in cw]
    dom = dom2
assert len(dom) == 16
assert len(set(tuple(w) for w in cw)) == 12870, "should still be all distinct at dom 16"

# the diagnostic fold: 16 -> 8
gamma = random.randrange(p)
f8, dom8 = fold(cf, dom, gamma)
img = [tuple(fold(w, dom, gamma)[0]) for w in cw]

classes = Counter(img)
distinct_total = len(classes)
close_mask = [dist(list(im), f8) <= 0.5 for im in img]
codewords_close = sum(close_mask)
distinct_close = len(set(im for im, c in zip(img, close_mask) if c))

print(f"folded all {len(cw)} codewords 16 -> 8 (gamma={gamma}):")
print(f"  distinct images TOTAL      : {distinct_total}")
print(f"  codewords staying close    : {codewords_close}")
print(f"  distinct images among close: {distinct_close}")
print(f"  --> {'EXIT-dominated' if distinct_total > 1000 else 'MERGE-dominated'}: "
      f"{len(cw) - codewords_close} of {len(cw)} left the ball; "
      f"merge compressed the {codewords_close} survivors by "
      f"{codewords_close - distinct_close}")

# structural prediction: survival <=> #full antipodal pairs in S
def full_pairs(S):
    st = set(S)
    return sum(1 for a in S if (p - a) % p in st) // 2

by_pairs = Counter()
close_by_pairs = Counter()
for S, c in zip(subsets, close_mask):
    fp = full_pairs(S)
    by_pairs[fp] += 1
    if c:
        close_by_pairs[fp] += 1
print("\n  #full-antipodal-pairs in S  ->  (total sets, sets staying close):")
for fp in sorted(by_pairs):
    print(f"     {fp} pairs: {by_pairs[fp]:>5} sets, {close_by_pairs[fp]:>4} close")
print(f"  antipodal family C(8,4) = {comb(8, 4)}; pure structural survivors = "
      f"sets with 4 full pairs = {by_pairs[4]}")

# class-size histogram (merge structure among ALL, not just close)
size_hist = Counter(classes.values())
print("\n  preimage class-size histogram (image multiplicity -> #images):",
      dict(sorted(size_hist.items())))
