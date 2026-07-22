"""
Experiment 15: low-weight ideal relations at deployment scale.

For KoalaBear p = 2^31 - 2^24 + 1 and the order-s subgroup G = <w> (s = 2^21):
find explicit relations  +-w^i +- w^j +- w^k (+- w^l) = 0 (mod p)  with exponents
in [0, s/2) -- i.e. weight-3/4 vectors in the reduction ideal ker(Z[zeta_s] -> F_p)
with {-1,0,1} coefficients. Each is an 'arithmetic accident' that merges structural
useful-family classes (F3 mechanism). Their abundance at 31-bit p demonstrates that
the '|F| large' hypothesis of the hyperbola conjecture is quantitatively p >> 3^{s/2},
NOT p >> 2^128, i.e. unattainable at any deployment scale.

Predicted hit rate for weight-3 sampling: a random pair (i, j) gives w^i + w^j; it
completes to a relation iff -(w^i + w^j) lies in G, which has density s/(p-1) ~ 2^-10
(for s = 2^21). We verify the rate and print explicit certified relations.
Also: BabyBear p = 2^31 - 2^27 + 1 with s = 2^24 (density 2^-7).
"""
import random

random.seed(2)

def find_gen(p, fac):
    for g in range(2, 100):
        if all(pow(g, (p - 1) // f, p) != 1 for f in fac):
            return g
    raise ValueError

def dlog_in_subgroup(y, w, s, p):
    # baby-step giant-step for order-s subgroup
    import math
    mm = int(math.isqrt(s)) + 1
    table = {}
    x = 1
    for j in range(mm):
        table.setdefault(x, j)
        x = x * w % p
    winv = pow(w, (s - 1) * mm % s, p)  # w^{-m}
    gam = y
    for i in range(mm):
        if gam in table:
            return (i * mm + table[gam]) % s
        gam = gam * winv % p
    return None

for name, p, fac, a2 in (("KoalaBear", 2**31 - 2**24 + 1, [2, 127], 24),
                         ("BabyBear", 2**31 - 2**27 + 1, [2, 3, 5, 15], 27)):
    # p - 1 = 2^a2 * odd
    odd = (p - 1) >> a2
    # distinct prime factors of p-1 for generator test
    def prime_facs(m):
        fs, d = set(), 2
        while d * d <= m:
            if m % d == 0:
                fs.add(d)
                while m % d == 0:
                    m //= d
            d += 1
        if m > 1:
            fs.add(m)
        return fs
    fac = prime_facs(p - 1)
    g = find_gen(p, fac)
    s = 2 ** 21 if name == "KoalaBear" else 2 ** 24
    w = pow(g, (p - 1) // s, p)
    assert pow(w, s, p) == 1 and pow(w, s // 2, p) == p - 1
    half = s // 2
    exp_density = s / (p - 1)
    # weight-3 sampling: random i, j < s/2, check if -(w^i + w^j) or (w^i - w^j) etc in G
    trials, hits, examples = 20000, 0, []
    for _ in range(trials):
        i, j = random.randrange(half), random.randrange(half)
        if i == j:
            continue
        v = (pow(w, i, p) + pow(w, j, p)) % p
        if v and pow(v, s, p) == 1:            # -v = w^k for some k (since -1 = w^{s/2})
            hits += 1
            if len(examples) < 3:
                kk = dlog_in_subgroup((p - v) % p, w, s, p)
                # relation: w^i + w^j + w^kk = 0  (reduce kk to basis w/ sign)
                if kk is not None:
                    sign, kb = (1, kk) if kk < half else (-1, kk - half)
                    chk = (pow(w, i, p) + pow(w, j, p)
                           + sign * pow(w, kb, p)) % p
                    examples.append((i, j, sign, kb, chk == 0))
    print(f"{name}: p = {p}, s = 2^{s.bit_length()-1}, subgroup density {exp_density:.2e}")
    print(f"  weight-3 sampling: {hits}/{trials} hits (rate {hits/trials:.2e}, "
          f"predicted ~{exp_density:.2e})")
    for i, j, sg, kb, ok in examples:
        print(f"  certified relation: w^{i} + w^{j} {'+' if sg>0 else '-'} w^{kb} "
              f"= 0 mod p   verified={ok}")
    # extrapolated total number of weight-3 ideal vectors
    tot3 = (half * (half - 1) / 2) * exp_density
    print(f"  => expected # weight-3 {{-1,0,1}} ideal vectors ~ {tot3:.2e} "
          f"(each merges structural classes; '|F| large' fails at this scale)\n")
