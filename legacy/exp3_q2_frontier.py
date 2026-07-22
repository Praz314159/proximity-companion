"""
Experiment 3: the even-q frontier over Z[zeta_16].

Main hypothesis (quantized ladder), from the recursion
  {e_1 = 0} class = antipodal unions <-> subsets of mu_{s/2} (squares);
  on that class, odd e_i vanish automatically and even e_i reduce to e_i on squares:
  H3: M_struct(2^a, r, q) = C(s/2^t, r/2^t) with t = ceil(log2(q+1)),
      maximizer = unions of mu_{2^t}-cosets (lambda = all zero),
      whenever 2^t | r. Even q collapses to the next odd level: no free lunch.
Boundary question (open, no prediction): what happens when 2^t does NOT divide r?
  The coset chain is infeasible there; enumeration tells us the true optimum.
"""

import sys
from math import comb, ceil, log2

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from useful_families import buckets_zeta

s = 16


def ladder_pred(s, r, q):
    t = ceil(log2(q + 1))
    if r % (2 ** t) == 0 and s % (2 ** t) == 0:
        return comb(s // 2 ** t, r // 2 ** t)
    return None  # no prediction


def is_coset_union(exps, s, h):
    """Is the exponent set a union of cosets of the order-h subgroup {0, s/h, 2s/h...}
    (i.e., closed under adding s/h mod s)?"""
    st = set(exps)
    return all((e + s // h) % s in st for e in st)


for r in (8, 6, 4, 7, 5):
    for q in (2, 3, 4, 5):
        if q >= r:
            continue
        cnt, reps = buckets_zeta(s, r, q)
        (key, mx) = cnt.most_common(1)[0]
        pred = ladder_pred(s, r, q)
        t = ceil(log2(q + 1))
        # how many buckets attain the max, and what do maximizers look like?
        n_max = sum(1 for v in cnt.values() if v == mx)
        wit = reps[key][:mx]
        zero_key = all(all(c == 0 for c in vec) for vec in key)
        coset = all(is_coset_union(S, s, 2 ** t) for S in wit)
        print(f"r={r} q={q}: max={mx} (pred={pred}) at#buckets={n_max} "
              f"lambda=0? {zero_key}  witnesses are mu_{2**t}-coset unions? {coset}")
        if pred is not None and mx != pred:
            print(f"  *** LADDER VIOLATION: max={mx} != pred={pred}")
            for S in wit[:10]:
                print(f"      witness exps: {S}")
        if pred is None:
            print(f"      boundary case detail: top-5 buckets: "
                  f"{[v for _, v in cnt.most_common(5)]}")
            for S in wit[:min(6, mx)]:
                print(f"      witness exps: {S}")
