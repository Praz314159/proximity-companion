"""Gate: the channel form of the folded functionals (ch3 blue pass,
2026-08-10).

Claims verified here, backing the manuscript's cut:interleave /
cut:channel / cut:topstratum (streamlined_notes_v2 ch3):

(1) SPECTRAL INTERLEAVING: the fold decomposition interleaves in
    spectral coordinates, c_m(w_e) = c_{2m}(w), c_m(w_od) =
    c_{2m+1}(w).
(2) SYNDROME INTERLEAVING (cut:interleave): for k odd, with b the
    level-s syndrome (b_j = (-1)^j c_{k+j}) and b^e, b^od the
    level-s/2 channel syndromes at dimensions ke = (k+1)/2,
    kod = (k-1)/2:
        b_{2i} = (-1)^i b^od_i,    b_{2i+1} = -(-1)^i b^e_i,
    with the index ranges matching exactly.
(3) CHANNEL FORM (cut:channel): for every folded set Y and every j
    in the window,
        beta_{2u}(Y)   =  (-1)^u sum_a b^od_{a+u} e_a(Y),
        beta_{2u+1}(Y) = -(-1)^u sum_a b^e_{a+u}  e_a(Y):
    every folded functional is a shifted channel-syndrome pairing.
(4) TOP STRATUM (cut:topstratum): at the rung, |Y| = ke, the
    exhaustive set identity — beta_0(Y) = 0 iff the slot set
    T = mu_{s/2} \\ Y lies in the odd channel's rung cut (order-kod
    divided difference of w_od over T vanishes), and the pairing
    identity beta_0(Y) = sum_a b^od_a e_a(Y) holds on the nose.
"""

GATE = {
    "labels": ["cut:interleave", "cut:channel", "cut:topstratum"],
    "notes": "folded functionals = shifted channel syndromes; top "
             "stratum = odd channel's cut one level down (exact)",
    "status": "FRONTIER",
    "runtime": "cpu-seconds",
    "datasets": [],
    "instruments": [],
    "supersedes": [],
    "regenerate": "python3 gates/frontier/gate_channel_form.py",
}

import functools
import random
import time
from itertools import combinations

print = functools.partial(print, flush=True)
random.seed(11)
t0 = time.time()
checks = []


def check(msg, ok):
    checks.append(ok)
    print(("  PASS  " if ok else "  FAIL  ") + msg)


def _factor(m):
    fs, d = [], 2
    while m > 1:
        while m % d == 0:
            fs.append(d)
            m //= d
        d += 1
    return fs


def subgroup(p, m):
    """mu_m in F_p as powers of an exact-order-m element."""
    for cand in range(2, p):
        x = pow(cand, (p - 1) // m, p)
        if all(pow(x, m // q, p) != 1 for q in set(_factor(m))):
            return [pow(x, i, p) for i in range(m)]
    raise RuntimeError("no order-m element")


def spectral(p, dom, vals):
    """c_m with w(x) = sum_m c_m x^m: c_m = (1/N) sum w(x) x^{-m}."""
    N = len(dom)
    iN = pow(N, p - 2, p)
    return [sum(v * pow(pow(x, p - 2, p), m, p) for x, v in
                zip(dom, vals)) * iN % p for m in range(N)]


def esym(p, xs, upto):
    e = [1] + [0] * upto
    for x in xs:
        for i in range(upto, 0, -1):
            e[i] = (e[i] + x * e[i - 1]) % p
    return e


def dd(p, xs, ys):
    tot = 0
    for i, xi in enumerate(xs):
        c = ys[i]
        for j, xj in enumerate(xs):
            if j != i:
                c = c * pow((xi - xj) % p, p - 2, p) % p
        tot = (tot + c) % p
    return tot


for p in (97, 65537):
    s, k = 16, 7
    n, r = s // 2, k + 1
    ke, kod = (k + 1) // 2, (k - 1) // 2
    dom = subgroup(p, s)
    dom_h = subgroup(p, n)
    assert sorted(set(x * x % p for x in dom)) == sorted(dom_h)
    print(f"\n=== (16,7), p = {p} ===")

    w = [random.randrange(p) for _ in range(s)]
    wmap = dict(zip(dom, w))
    i2 = pow(2, p - 2, p)
    we, wod = {}, {}
    for x in dom:
        y = x * x % p
        if y in we:
            continue
        a, b_ = wmap[x], wmap[(-x) % p]
        we[y] = (a + b_) * i2 % p
        wod[y] = (a - b_) * i2 % p * pow(x, p - 2, p) % p

    c = spectral(p, dom, w)
    c_od = spectral(p, dom_h, [wod[y] for y in dom_h])
    c_ev = spectral(p, dom_h, [we[y] for y in dom_h])
    check("spectral interleaving c_{2m} = c_m(w_e), "
          "c_{2m+1} = c_m(w_od)",
          all(c[2 * m] == c_ev[m] and c[2 * m + 1] == c_od[m]
              for m in range(n)))

    b = [(-1) ** j % p * c[k + j] % p for j in range(s - r + 1)]
    b_od = [(-1) ** j % p * c_od[kod + j] % p for j in range(n - kod)]
    b_ev = [(-1) ** j % p * c_ev[ke + j] % p for j in range(n - ke)]
    check(f"index ranges match ({len(b)} = {len(b_od)} + {len(b_ev)})",
          len(b) == len(b_od) + len(b_ev))
    check("syndrome interleaving b_{2i} = (-1)^i b^od_i, "
          "b_{2i+1} = -(-1)^i b^e_i",
          all(b[2 * i] == (-1) ** i % p * b_od[i] % p
              for i in range(len(b_od)))
          and all(b[2 * i + 1] == (-1) ** (i + 1) % p * b_ev[i] % p
                  for i in range(len(b_ev))))

    def bt(i):
        return b[i] if 0 <= i < len(b) else 0

    def bo(i):
        return b_od[i] if 0 <= i < len(b_od) else 0

    def be(i):
        return b_ev[i] if 0 <= i < len(b_ev) else 0

    good = True
    for lp in range(0, 7):
        for Y in [random.sample(dom_h, lp) for _ in range(20)]:
            e = esym(p, Y, lp)
            for j in range(0, s - r + 1 - 2 * lp):
                beta = sum((-1) ** m % p * bt(2 * m + j) % p * e[m]
                           for m in range(lp + 1)) % p
                u, par = j // 2, j % 2
                sgn = (-1) ** (u + par) % p
                src = be if par else bo
                rhs = sgn * sum(src(m + u) * e[m]
                                for m in range(lp + 1)) % p
                good &= beta == rhs
    check("channel form of beta_j (strata 0..6, all j, 20 samples "
          "each)", good)

    good = True
    for Y in combinations(dom_h, ke):
        e = esym(p, list(Y), ke)
        beta0 = sum((-1) ** m % p * bt(2 * m) % p * e[m]
                    for m in range(ke + 1)) % p
        pair = sum(bo(m) * e[m] for m in range(ke + 1)) % p
        T = [y for y in dom_h if y not in Y]
        d = dd(p, T, [wod[y] for y in T])
        good &= (beta0 == 0) == (d == 0) and beta0 == pair
    check("top stratum: exhaustive set identity with the odd rung "
          "cut + exact pairing", good)

print(f"\n{'ALL PASS' if all(checks) else 'FAILURES'} "
      f"({len(checks)} checks, {time.time() - t0:.0f}s)")
