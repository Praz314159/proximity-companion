"""
Experiment 4: test the quantized-ladder law at s = 32 (rule out s=16 coincidence).

Law under test (from s=16 data):
  M_struct(2^a, r, q) = C(s/2^t - [r0 != 0], floor(r / 2^t)),
  t = ceil(log2(q+1)), r0 = r mod 2^t,
  maximizers: fixed r0-subset R inside one mu_{2^t}-coset + variable full cosets.
Enumerating r in {4, 5, 6} (C(32,6) ~ 9e5) for q in {1, 2, 3, 4}.
"""

import sys
from math import comb, ceil, log2

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from useful_families import buckets_zeta

s = 32

def law(s, r, q):
    t = ceil(log2(q + 1))
    ct = 2 ** t
    if ct > s:
        return None
    r0 = r % ct
    return comb(s // ct - (1 if r0 else 0), r // ct)

for r in (4, 5, 6):
    for q in (1, 2, 3, 4):
        if q >= r:
            continue
        cnt, reps = buckets_zeta(s, r, q)
        (key, mx) = cnt.most_common(1)[0]
        pred = law(s, r, q)
        n_max = sum(1 for v in cnt.values() if v == mx)
        wit = reps[key][:3]
        status = "OK" if mx == pred else "*** VIOLATION ***"
        print(f"r={r} q={q}: max={mx} pred={pred} ties={n_max}  {status}")
        if mx != pred:
            for S in wit:
                print(f"    witness: {S}")
