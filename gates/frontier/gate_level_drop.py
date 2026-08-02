r"""Frontier gate: the level drop (journal 2026-08-02d; claims proven in
discussion for v2 ch. 5 sec 5.6, prose not yet landed -- promote to
gates/ch5_engine/ when it is).

Claims gated, at (s,k) = (16,7) exhaustively and (32,15) by W-enumeration:

G1 (dictionary): psi_Y(x) = psi_Y(x') <=> Delta_S(w) = 0 for
    S = fibers(Y) u {x,x'}, Delta_S = leading divided difference
    (agreement functional; complement pairing form).
G2 (level drop): Delta_S(w) = c0 + sigma1*c1 + sigma2*c2 where
    c_i = <B_i, wtilde(W)>, W = mu_{s/2} \ (Y u {x^2,x'^2}),
    wtilde = coeffs of prod_{u in W}(1-uz), sigma1 = x+x',
    sigma2 = x*x', and B0_j = w_{k+2j}, B1_j = w_{k+2j+1},
    B2_j = w_{k+2j+2} (interleaved syndrome slices = channel
    syndromes).
G3 (loss position): per-W multiplicity census of vanishing local
    conditions: joint zeros (c0=c1=c2=0), per-W counts, max
    non-joint multiplicity. The recursion coefficient is O(1) iff
    non-joint multiplicities are bounded.
M (mutation): a corrupted codeword value breaks G0 annihilation; a
    corrupted syndrome slot breaks the G2 channel identity against the
    direct divided difference. Hardened standard (work counters pin
    the W-enumeration and G1 pair populations by closed form).
"""

GATE = {
    "labels": ["frontier:level-drop (journal 2026-08-02d; future eng labels, sec 5.6)"],
    "notes": "v2 ch.5 sec 5.6 (The Derived Families) -- pending prose",
    "status": "FRONTIER",
    "runtime": "cpu-minutes",
    "datasets": [],
    "instruments": [],
    "supersedes": ["suite/s22_level_drop_DRAFT.py"],
    "regenerate": "python3 gates/frontier/gate_level_drop.py",
}
import random
from itertools import combinations
from collections import Counter
from math import comb

random.seed(20260802)


def make_field(p, g):
    assert pow(g, p - 1, p) == 1
    for q in factorize(p - 1):
        assert pow(g, (p - 1) // q, p) != 1, (p, g, q)
    return g


def factorize(n):
    fs, d = set(), 2
    while d * d <= n:
        while n % d == 0:
            fs.add(d); n //= d
        d += 1
    if n > 1:
        fs.add(n)
    return fs


def inv(a, p):
    return pow(a, p - 2, p)


def polymul(a, b, p):
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                out[i + j] = (out[i + j] + ai * bj) % p
    return out


def prod_lin(roots, p):
    """coeffs of prod (1 - r z)."""
    out = [1]
    for r in roots:
        out = polymul(out, [1, (-r) % p], p)
    return out


def _dft(vals, mu, s, p, sinv):
    out = []
    for m in range(s):
        acc = 0
        for v, x in zip(vals, mu):
            acc += v * inv(pow(x, m, p), p)
        out.append(acc % p * sinv % p)
    return out


def lagrange_eval(xs, ys, t, p):
    """interpolant through (xs, ys), evaluated at t."""
    acc = 0
    for i, (xi, yi) in enumerate(zip(xs, ys)):
        num, den = 1, 1
        for j, xj in enumerate(xs):
            if j != i:
                num = num * ((t - xj) % p) % p
                den = den * ((xi - xj) % p) % p
        acc = (acc + yi * num % p * inv(den, p)) % p
    return acc


def run_cell(s, k, p, g, words, exhaustive_pairs, w_labels):
    zeta = pow(g, (p - 1) // s, p)
    mu = [pow(zeta, i, p) for i in range(s)]
    mu2 = sorted({x * x % p for x in mu})
    kod = (k - 1) // 2
    print(f"\n=== cell (s,k)=({s},{k}) p={p} kod={kod} ===")

    for wi, vals in enumerate(words):
        wm = _dft(vals, mu, s, p, inv(s % p, p))
        # sanity: reconstruct one value
        x0 = mu[3]
        assert sum(wm[m] * pow(x0, m, p) for m in range(s)) % p == vals[3]

        def delta_direct(Sbar):
            a = prod_lin(Sbar, p)
            return sum(wm[k + i] * a[i] for i in range(len(a))) % p

        # G0 sanity: codeword => all Delta vanish (test on first word only)
        if wi == 0:
            cw = [sum(random.randrange(p) * 0 + (3 * pow(x, d, p)) for d in range(k)) % p for x in mu]
            cwm = _dft(cw, mu, s, p, inv(s % p, p))
            for _ in range(20):
                Ss = random.sample(mu, k + 1)
                Sb = [x for x in mu if x not in Ss]
                a = prod_lin(Sb, p)
                d0 = sum(cwm[k + i] * a[i] for i in range(len(a))) % p
                assert d0 == 0, "codeword Delta nonzero: convention bug"
            print("  G0 codeword-annihilation: OK")

        # --- W-enumeration: G2 identity + G3 census ---
        slices = lambda j, t: wm[k + 2 * j + t] if k + 2 * j + t < s else 0
        joint_zero = 0
        mult_hist = Counter()
        max_nonjoint = 0
        total_vanish = 0
        total_conds = 0
        id_checked = 0
        wsize = s // 2 - kod - 2
        for W in combinations(mu2, wsize):
            wt = prod_lin(W, p)  # prod (1 - u z), len wsize+1
            c = [sum(wt[j] * slices(j, t) for j in range(len(wt))) % p for t in (0, 1, 2)]
            Yplus = [u for u in mu2 if u not in W]
            m_W = 0
            n_W = 0
            for pair_sq in combinations(Yplus, 2):
                u1, u2 = pair_sq
                r1 = next(x for x in mu if x * x % p == u1)
                r2 = next(x for x in mu if x * x % p == u2)
                for e1 in (1, -1):
                    for e2 in (1, -1):
                        x, xp = e1 * r1 % p, e2 * r2 % p
                        s1, s2 = (x + xp) % p, x * xp % p
                        val = (c[0] + s1 * c[1] + s2 * c[2]) % p
                        n_W += 1
                        if val == 0:
                            m_W += 1
                        # G2 spot identity check (sampled)
                        if id_checked < (5000 if exhaustive_pairs else 1500) and random.random() < 0.05:
                            Y = [u for u in Yplus if u not in pair_sq]
                            Sset = set()
                            for y in Y:
                                ry = next(z for z in mu if z * z % p == y)
                                Sset.update([ry, (-ry) % p])
                            Sset.update([x, xp])
                            Sbar = [z for z in mu if z not in Sset]
                            assert delta_direct(Sbar) == val, "G2 IDENTITY FAILURE"
                            id_checked += 1
            total_vanish += m_W
            total_conds += n_W
            if c[0] == 0 and c[1] == 0 and c[2] == 0:
                joint_zero += 1
                assert m_W == n_W
            else:
                mult_hist[m_W] += 1
                max_nonjoint = max(max_nonjoint, m_W)
        assert total_conds == comb(len(mu2), wsize) * comb(kod + 2, 2) * 4, \
            f"work counter: W-enumeration conditions s={s}"
        assert id_checked >= 50, \
            f"work counter: G2 identity samples s={s} ({id_checked})"
        print(f"  word[{w_labels[wi]}]: G2 identity OK on {id_checked} samples; "
              f"conds={total_conds}, vanish={total_vanish} "
              f"(rate {total_vanish/total_conds:.2e}, 1/p={1/p:.2e})")
        print(f"    G3: joint-zero W's = {joint_zero}; "
              f"max non-joint mult = {max_nonjoint}; "
              f"non-joint hist (mult:count) = "
              f"{dict(sorted(mult_hist.items())[:8])}"
              f"{' ...' if len(mult_hist) > 8 else ''}")

        # --- G1 dictionary: psi collisions vs Delta, exhaustive over cores ---
        if exhaustive_pairs:
            mism = 0
            checked = 0
            for Y in combinations(mu2, kod):
                fib = set()
                for y in Y:
                    ry = next(z for z in mu if z * z % p == y)
                    fib.update([ry, (-ry) % p])
                avail = [z for z in mu if z * z % p not in Y]
                wev, wod = {}, {}
                for y in Y:
                    ry = next(z for z in mu if z * z % p == y)
                    wv = vals[mu.index(ry)]
                    wvm = vals[mu.index((-ry) % p)]
                    wev[y] = (wv + wvm) * inv(2, p) % p
                    wod[y] = (wv - wvm) * inv(2 * ry, p) % p
                ys = list(Y)
                psi = {}
                for x in avail:
                    u = x * x % p
                    gv = lagrange_eval(ys, [wev[y] for y in ys], u, p) if kod else 0
                    hv = lagrange_eval(ys, [wod[y] for y in ys], u, p) if kod else 0
                    V = 1
                    for y in ys:
                        V = V * ((u - y) % p) % p
                    psi[x] = (vals[mu.index(x)] - gv - x * hv) % p * inv(V, p) % p
                for x, xp in combinations(avail, 2):
                    if xp == (-x) % p:
                        continue
                    Sset = fib | {x, xp}
                    Sbar = [z for z in mu if z not in Sset]
                    dv = delta_direct(Sbar)
                    coll = psi[x] == psi[xp]
                    if coll != (dv == 0):
                        mism += 1
                    checked += 1
            n_avail = s - 2 * kod
            assert checked == comb(len(mu2), kod) * (comb(n_avail, 2)
                                                     - n_avail // 2), \
                f"work counter: G1 (Y,pair) population s={s}"
            print(f"    G1 dictionary: {checked} (Y,pair) checked, mismatches = {mism}"
                  + ("  OK" if mism == 0 else "  FAILURE"))
            assert mism == 0, f"G1 DICTIONARY FAILURE: {mism} mismatches"


def main():
    # s = 16, k = 7, exhaustive; p = 65537 (g=3) and 97 (g=5)
    for p, g in [(65537, 3), (97, 5)]:
        make_field(p, g)
        zeta = pow(g, (p - 1) // 16, p)
        mu = [pow(zeta, i, p) for i in range(16)]
        words, labels = [], []
        for t in range(3):
            words.append([random.randrange(p) for _ in range(16)])
            labels.append(f"rand{t}")
        words.append([(pow(x, 7, p) + pow(x, 15, p)) % p for x in mu])
        labels.append("top x^7+x^15")
        run_cell(16, 7, p, g, words, True, labels)

    # s = 32, k = 15: W-enumeration full, dictionary sampled off (cost)
    p, g = 65537, 3
    zeta = pow(g, (p - 1) // 32, p)
    mu = [pow(zeta, i, p) for i in range(32)]
    words = [[random.randrange(p) for _ in range(32)] for _ in range(2)]
    labels = ["rand0", "rand1"]
    words.append([(pow(x, 15, p) + pow(x, 31, p)) % p for x in mu])
    labels.append("top x^15+x^31")
    run_cell(32, 15, p, g, words, False, labels)

    # M: mutation controls (small cell s=16, p=97; single objects)
    s, k, p, g = 16, 7, 97, 5
    zeta = pow(g, (p - 1) // s, p)
    mu = [pow(zeta, i, p) for i in range(s)]
    sinv = inv(s % p, p)
    # 1) corrupted codeword value fails G0 annihilation
    cw = [(3 * pow(x, 5, p) + 11 * pow(x, 2, p)) % p for x in mu]
    Ss = mu[:k + 1]
    Sb = [x for x in mu if x not in Ss]
    a = prod_lin(Sb, p)
    cwm = _dft(cw, mu, s, p, sinv)
    d0 = sum(cwm[k + i] * a[i] for i in range(len(a))) % p
    assert d0 == 0, "M sanity: codeword annihilated"
    cw_bad = list(cw)
    cw_bad[0] = (cw_bad[0] + 1) % p
    cbm = _dft(cw_bad, mu, s, p, sinv)
    d1 = sum(cbm[k + i] * a[i] for i in range(len(a))) % p
    assert d1 != 0, "M: corrupted codeword still annihilated"
    # 2) corrupted syndrome slot breaks the G2 channel identity
    vals = [random.randrange(p) for _ in range(s)]
    wm = _dft(vals, mu, s, p, sinv)
    mu2 = sorted({x * x % p for x in mu})
    W = tuple(mu2[:3])
    wt = prod_lin(W, p)
    Yplus = [u for u in mu2 if u not in W]
    x, xp = (next(z for z in mu if z * z % p == Yplus[0]),
             next(z for z in mu if z * z % p == Yplus[1]))
    Sset = {x, xp}
    for y in Yplus[2:]:
        ry = next(z for z in mu if z * z % p == y)
        Sset.update([ry, (-ry) % p])
    Sbar = [z for z in mu if z not in Sset]
    aa = prod_lin(Sbar, p)
    dv = sum(wm[k + i] * aa[i] for i in range(len(aa))) % p
    sl = lambda wmv, j, t: wmv[k + 2 * j + t] if k + 2 * j + t < s else 0
    cs = [sum(wt[j] * sl(wm, j, t) for j in range(len(wt))) % p
          for t in (0, 1, 2)]
    val = (cs[0] + (x + xp) * cs[1] + x * xp * cs[2]) % p
    assert val == dv, "M sanity: G2 identity on the control instance"
    wm_bad = list(wm)
    wm_bad[k] = (wm_bad[k] + 1) % p
    cs_b = [sum(wt[j] * sl(wm_bad, j, t) for j in range(len(wt))) % p
            for t in (0, 1, 2)]
    val_b = (cs_b[0] + (x + xp) * cs_b[1] + x * xp * cs_b[2]) % p
    assert val_b != dv, "M: corrupted syndrome passes the G2 identity"
    print("\n  M: mutation controls live (corrupted codeword fails G0; "
          "corrupted syndrome fails the G2 identity)")
    print("gate_level_drop: ALL PASS")


if __name__ == "__main__":
    import sys
    main()
    sys.exit(0)
