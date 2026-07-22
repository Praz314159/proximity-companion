"""
Full attack table for the grand list decoding challenge: all four challenge rates
(1/2, 1/4, 1/8, 1/16), two field regimes:
  (a) paper's Sec 6.4 instantiation: F = sextic ext of KoalaBear, log2|F| = 185.93
      -> need log2 M >= 57.93
  (b) general challenge worst case |F| < 2^256 -> need log2 M >= 128.
Fixed: n = 2^21 domain (s_il = 1 row; deficit is essentially s_il-independent),
k = rho * n, s_G ranges over powers of two <= n, rung t, k-window enforced.
Also reports the paper-style antipodal-only (q<=1) optimum for comparison, and the
hyperbola ceiling delta_min - H2(rho)/lambda_F (structural-framework limit).
"""
from math import comb, log2

def H2(x):
    return 0.0 if x <= 0 or x >= 1 else -x * log2(x) - (1 - x) * log2(1 - x)

def optimize(n, k, lamF):
    dmin = 1 - (k - 1) / n
    best_all, best_anti = None, None
    s_G = 4
    while s_G <= n:
        m = n // s_G
        t = 1
        while 2 ** t <= s_G:
            q = 2 ** t - 1
            r_lo = -(-k // m)
            r_hi = min((k - 1) // m + q + 1, s_G - 1)
            for r in range(max(r_lo, 1), r_hi + 1):
                if not ((r - q - 1) * m < k <= r * m):
                    continue
                b, r0 = divmod(r, 2 ** t)
                avail = s_G // 2 ** t - (1 if r0 else 0)
                if not (0 <= b <= avail):
                    continue
                M = comb(avail, b)
                if M < 2 or log2(M) < lamF:
                    continue
                delta = 1 - r / s_G
                rec = (delta, t, s_G, r, log2(M))
                if best_all is None or delta < best_all[0]:
                    best_all = rec
                if t == 1 and (best_anti is None or delta < best_anti[0]):
                    best_anti = rec
            t += 1
        s_G *= 2
    return dmin, best_anti, best_all

n = 2 ** 21
for lamF, tag in ((185.932 - 128, "sextic KoalaBear |F|=2^185.9"),
                  (256 - 128, "worst-case |F|=2^256")):
    print(f"=== lambda_F = {lamF:.2f}  ({tag}) ===")
    print(f"{'rate':>6} {'capacity':>9} {'antipodal q<=1':>15} {'ladder d*':>10} "
          f"{'t':>3} {'s_G':>9} {'log2M':>7} {'deficit':>9} {'hyperbola ceil':>15}")
    for num, den in ((1, 2), (1, 4), (1, 8), (1, 16)):
        k = n * num // den
        dmin, anti, allb = optimize(n, k, lamF)
        rho = num / den
        ceil_d = dmin - H2(rho) / lamF
        a = f"{anti[0]:.6f}" if anti else "none"
        if allb:
            d, t, sg, r, lm = allb
            print(f"{num}/{den:>4} {dmin:>9.6f} {a:>15} {d:>10.6f} {t:>3} {sg:>9} "
                  f"{lm:>7.2f} {dmin - d:>9.6f} {ceil_d:>15.6f}")
        else:
            print(f"{num}/{den:>4} {dmin:>9.6f} {a:>15} {'none':>10}")
    print()
