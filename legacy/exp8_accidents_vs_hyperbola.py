"""
Experiment 8 (revised): do finite-field accidents beat the HYPERBOLA invariant?

Invariant (writeup S4, characteristic 0):   Delta * log2|Lambda| <= H2(1 - delta) = H2(r/s).
A (s,r,q) useful family, used at its DEEPEST deficit (k minimal in the C.5 window
(r-q-1)m < k <= rm, i.e. k = (r-q-1)m + 1), certifies
    |Lambda(C, delta=1-r/s)| >= M(s,r,q)    at deficit Delta = (q+1)/s.
This is where the structural construction is near-tight against the hyperbola (unlike
rate 1/2, which forces a suboptimal deficit). Accidents inflate M at FIXED (s,r,q),
hence fixed Delta and delta, so they can only raise the product Delta*log2 M. We ask
whether they cross H2(r/s), and at what field size.

Crossing threshold: the family beats the hyperbola iff
    M > 2^{ H2(r/s) * s / (q+1) } =: M_cross.
"""

import sys
from math import comb, log2

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from useful_families import buckets_fp, buckets_zeta, is_prime


def H2(x):
    if x <= 0 or x >= 1:
        return 0.0
    return -x * log2(x) - (1 - x) * log2(1 - x)


def primes_1_mod_upto(s, lo, hi):
    out = []
    p = max(lo, s + 1)
    p += (1 - p) % s
    while p <= hi:
        if is_prime(p):
            out.append(p)
        p += s
    return out


s = 16
print(f"s = {s}. Families at deepest deficit Delta=(q+1)/s, radius delta=1-r/s, "
      f"hyperbola bound H2(r/s).")
print(f"Crossing threshold M_cross = 2^(H2(r/s)*s/(q+1)); family beats hyperbola "
      f"iff M > M_cross.\n")
print(f"{'q':>2} {'r':>3} {'Delta':>7} {'H2':>6} {'Mstr':>6} {'ratioS':>7} "
      f"{'Mcross':>7} | {'Macc':>6} {'@p':>7} {'ratioA':>7} {'beats':>6} "
      f"{'p_max_beat':>10}")

primes = primes_1_mod_upto(s, s + 1, 200000)
results = []
for q in range(1, 8):
    for r in range(q + 1, s):
        rate = (r - q - 1) / s
        if rate <= 0:
            continue
        Delta = (q + 1) / s
        h = H2(r / s)
        if h == 0:
            continue
        cntz, _ = buckets_zeta(s, r, q)
        Mstr = max(cntz.values())
        ratioS = Delta * log2(Mstr) / h
        Mcross = 2 ** (h * s / (q + 1))

        best_acc, best_p, p_max_beat = Mstr, None, None
        for p in primes:
            m = max(buckets_fp(p, s, r, q).values())
            if m > best_acc:
                best_acc, best_p = m, p
            if m > Mcross and (p_max_beat is None or p > p_max_beat):
                p_max_beat = p
        ratioA = Delta * log2(best_acc) / h
        beats = "YES" if ratioA > 1.0 else "no"
        # only print the informative rows (structural already close, or a crossing)
        if ratioS > 0.6 or p_max_beat is not None:
            print(f"{q:>2} {r:>3} {Delta:>7.4f} {h:>6.3f} {Mstr:>6} {ratioS:>7.3f} "
                  f"{Mcross:>7.1f} | {best_acc:>6} {str(best_p):>7} {ratioA:>7.3f} "
                  f"{beats:>6} {str(p_max_beat):>10}")
        if p_max_beat is not None:
            results.append((q, r, p_max_beat, best_acc, Mcross, h))

print("\nSummary of crossings (accidents beat the hyperbola):")
if not results:
    print("  none.")
for q, r, p, m, mc, h in results:
    print(f"  s={s} q={q} r={r}: beaten up to p={p} (~2^{log2(p):.1f}); "
          f"M_cross={mc:.0f}, best accident M={m}. "
          f"Norm bound ~2^{log2((s//2) ** (s // 2)):.0f} caps danger primes.")
