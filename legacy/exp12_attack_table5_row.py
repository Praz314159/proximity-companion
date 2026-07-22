"""
Ladder-rung attack table for the grand list decoding challenge (ABF 2026/680, Sec 6.4.1).

Setting (paper's Table 5): B = KoalaBear prime 2^31 - 2^24 + 1, F = sextic extension,
k_total = 2^20, s_il * n = 2^21 (rate 1/2), target soundness 2^-128 via Lemma 6.12:
    soundness >= |Lambda| / (|F| + 2|Lambda|)  >= 2^-128   (needs |Lambda| >~ 2^-128 |F|).

Base code per row: C_B = RS[B, L, k_row], n_row = 2^21/s_il, k_row = 2^20/s_il.
Construction (rung t): G <= B* of order s_G | n_row (s_G power of two, s_G | 2^24),
m = n_row/s_G. Coset decomposition of G by mu_{2^t}. Family = fixed r0-subset R of one
coset (r0 = r mod 2^t) + all choices of b = floor(r/2^t) full cosets among the rest.
  usefulness q = 2^t - 1, |family| = C(s_G/2^t - (1 if r0 else 0), b)
  k-window: (r - q - 1) m < k_row <= r m ;  radius delta = 1 - r/s_G
  deficit from delta_min = 1 - (k_row-1)/n_row.
We find, per row, the minimum delta over all (t, s_G, r) with the soundness constraint,
and compare with the paper's antipodal-only optimum (t = 1, i.e. q <= 1) ~ 0.492.
"""
from math import comb, log2

pB = 2**31 - 2**24 + 1
logF = 6 * log2(pB)                 # sextic extension
target = 2.0 ** -128

def sound_ok(logM):
    # soundness lower bound |L|/(|F|+2|L|) >= 2^-128, in logs (avoid overflow)
    # equivalent to logM >= log2(target*(2^logF)/(1-2*target)) ~ logF - 128
    return logM >= logF - 128 + log2(1 / (1 - 2 * target))

print(f"KoalaBear p = {pB}, log2|F| = {logF:.3f}, need log2|Lambda| >= {logF-128:.3f}\n")
print(f"{'s_il':>5} {'n_row':>9} {'k_row':>9} | {'paper q<=1':>11} | "
      f"{'ladder delta*':>13} {'t':>3} {'s_G':>9} {'r':>9} {'log2 M':>8} {'deficit':>9}")

for e in range(0, 13):
    s_il = 2 ** e
    n_row = 2 ** 21 // s_il
    k_row = 2 ** 20 // s_il
    dmin = 1 - (k_row - 1) / n_row
    best = {}          # per max-t-allowed class: (delta, ...)
    best_all = None
    best_antipodal = None
    a = 0
    while 2 ** a <= min(n_row, 2 ** 24):
        a += 1
    smax = 2 ** (a - 1)
    s_G = 2
    while s_G <= smax:
        m = n_row // s_G
        t = 1
        while 2 ** t <= s_G:
            q = 2 ** t - 1
            # k-window: r >= k_row/m  and  r < k_row/m + q + 1
            r_lo = -(-k_row // m)                    # ceil
            r_hi = (k_row - 1) // m + q + 1          # r <= this (strict window)
            r_hi = min(r_hi, s_G - 1)
            for r in range(max(r_lo, 1), r_hi + 1):
                if not ((r - q - 1) * m < k_row <= r * m):
                    continue
                b, r0 = divmod(r, 2 ** t)
                ncos = s_G // 2 ** t
                avail = ncos - (1 if r0 else 0)
                if b > avail or b < 0:
                    continue
                M = comb(avail, b)
                if M < 2:
                    continue
                logM = log2(M)
                if not sound_ok(logM):
                    continue
                delta = 1 - r / s_G
                rec = (delta, t, s_G, r, logM, dmin - delta)
                if best_all is None or delta < best_all[0]:
                    best_all = rec
                if t == 1 and (best_antipodal is None or delta < best_antipodal[0]):
                    best_antipodal = rec
            t += 1
        s_G *= 2
    pa = f"{best_antipodal[0]:.6f}" if best_antipodal else "none"
    if best_all:
        d, t, sg, r, lm, df = best_all
        print(f"{s_il:>5} {n_row:>9} {k_row:>9} | {pa:>11} | {d:>13.6f} {t:>3} "
              f"{sg:>9} {r:>9} {lm:>8.2f} {df:>9.6f}")
    else:
        print(f"{s_il:>5} {n_row:>9} {k_row:>9} | {pa:>11} | none")
