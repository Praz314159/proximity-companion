"""
Experiment 6 (L2 groundwork): two claims that reshape Lemma L2.

CLAIM A (norm lemma, new tool): for distinct codewords c, c' of RS[F_p, L, k] with L
closed under negation, #fibers {x,-x} where c and c' agree at >= 1 point is <= k-1.
Proof via N_d(y) = d(x)d(-x) = d_e(y)^2 - y d_o(y)^2, deg <= k-1, nonzero.
Check: (i) random pairs stay below k-1; (ii) adversarial d (k-1 roots in distinct
fibers) meets the bound exactly -> the lemma is tight.

CLAIM B (heavy lists exist -> L2 must be excess-relative): damage the C.6 word
f0 = x^{rm} at b points (one per chosen fiber). At radius delta + b/n the full
C(16,8) list survives; codewords whose agreement contains all b damaged fibers have
|S_c| = b singletons and zero excess -> "singleton-heavy" codewords number
Theta(list size), so no absolute fewness lemma can hold.
"""

import random
import sys
from itertools import combinations
from math import comb

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from useful_families import subgroup

random.seed(7)
p, n, s, m, r = 193, 64, 16, 4, 8
k = 29
L = subgroup(p, n)
G = sorted(set(pow(x, m, p) for x in L))

# fibers: pair up x with -x
fibers = []
seen = set()
for x in L:
    if x not in seen:
        seen.update((x, (p - x) % p))
        fibers.append((x, (p - x) % p))
assert len(fibers) == n // 2


def rand_codeword():
    cf = [random.randrange(p) for _ in range(k)]
    return {x: sum(c * pow(x, i, p) for i, c in enumerate(cf)) % p for x in L}


# --- Claim A: random pairs ----------------------------------------------------
worst = 0
for _ in range(300):
    c1, c2 = rand_codeword(), rand_codeword()
    fa = sum(1 for a, b in fibers if c1[a] == c2[a] or c1[b] == c2[b])
    worst = max(worst, fa)
print(f"Claim A random: max fiber-agreements over 300 random pairs = {worst} "
      f"(bound k-1 = {k - 1})   {'OK' if worst <= k - 1 else 'VIOLATION'}")

# --- Claim A: adversarial tightness -------------------------------------------
# d = prod (x - x_i) with k-1 roots in k-1 DISTINCT fibers; c1 = c2 + d
roots = [fibers[i][random.randrange(2)] for i in range(k - 1)]
dvals = {}
for x in L:
    v = 1
    for rt in roots:
        v = v * (x - rt) % p
    dvals[x] = v
c2 = rand_codeword()
c1 = {x: (c2[x] + dvals[x]) % p for x in L}
fa = sum(1 for a, b in fibers if c1[a] == c2[a] or c1[b] == c2[b])
print(f"Claim A adversarial: fiber-agreements = {fa} (bound {k - 1})   "
      f"{'TIGHT' if fa == k - 1 else 'not tight'}")

# --- Claim B: damaged word has Theta(list)-many heavy codewords ---------------
b = 2
fw = {x: pow(x, r * m, p) for x in L}
# damage one point in each of b fibers whose G-image differs
dam_fibers = [fibers[0], fibers[1]]
gimg = [pow(fb[0], m, p) for fb in dam_fibers]
assert gimg[0] != gimg[1]
fdam = dict(fw)
for (a, _neg) in dam_fibers:
    fdam[a] = (fdam[a] + 1) % p     # corrupt one lift only

delta_pts = n - r * m + b           # allowed disagreements: 34 -> radius 34/64
heavy = total_in_list = 0
for S in combinations(G, r):
    # agreement of c_S with damaged f: fibers of S, minus damaged lifts inside
    Vroots = set(S)
    agree = 0
    singles = 0
    for (a, aneg) in fibers:
        in_fiber = pow(a, m, p) in Vroots  # whole fiber agrees with UNdamaged f
        if in_fiber:
            hits = (1 if fdam[a] == fw[a] else 0) + (1 if fdam[aneg] == fw[aneg] else 0)
            agree += hits
            if hits == 1:
                singles += 1
    if agree >= n - delta_pts:
        total_in_list += 1
        excess = agree - (n - delta_pts)
        if singles > excess:
            heavy += 1
print(f"Claim B: radius {delta_pts}/{n}: list size = {total_in_list} "
      f"(full C(16,8) = {comb(16, 8)}), heavy (|S_c| > excess) = {heavy} "
      f"= C(14,6) + ... prediction: sets containing both damaged fibers = "
      f"{comb(14, 6)}")
