"""Stage 50 — the fiber-max law tested at s=32 (notes
sec:sbc-surgery, 'The fiber-max law tested at s=32').

The s=16 coincidence M7 = 18 = L_max (stage 47) suggested a law
(max nondegenerate (b)-fiber = list maximum) that would collapse
conj:special-shell into the tier law. Lifting the computation to
(32,15,17) by meet-in-the-middle over exponent halves (C(30,15) ~
1.55e8 subsets, ~3 s) splits the law:

  1. s=16 reproduction: 1,704 nondegenerate near-members; M7 = 18
     at v = 4 with anatomy 6 doubled + 8 both-spike members + 4
     real-escaped (= stage 47's 10 + 8).
  2. s=32 IDENTITY REFUTED: M15 = 5,964 != 2,674 = L_max
     (ratio 2.23) — conj:special-shell stays separate.
  3. s=32 LOCALIZATION CONFIRMED: argmax again at the sign-flip
     value v = 4 (mirror -4 second, 5,908); anatomy 5,964 = 5,700
     doubled + 256 both-spike members + 8 real-escaped (the s=32
     image of 18 = 6 + 8 + 4; both-spike members 8 -> 256).

Conventions exactly as stage 47: S over (s/2-1)-subsets of
mu_s minus {+-1}; rho = 1/prod(S) = zeta^E, E = -sum(exps) mod s;
degenerate (skipped) iff rho is a fresh non-real point; value
v = Phi(1) = (1 - rho) prod_{r in S} (1 - r); fibers over nonzero
values; both-spike test Phi(-1) = 4 (the sign-flip weights).
"""
import os
import sys
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import vanish  # noqa: E402

P = 2130706433


def run_level(ss):
    half = ss // 2
    subsz = half - 1
    dom = vanish.subgroup(P, ss)
    assert pow(dom[1], half, P) == P - 1
    h1 = list(range(1, half))
    h2 = list(range(half + 1, ss))

    def half_tables(hexp):
        n = len(hexp)
        q = np.zeros(1 << n, dtype=np.uint64)
        size = np.zeros(1 << n, dtype=np.int8)
        esum = np.zeros(1 << n, dtype=np.int16)
        q[0] = 1
        vals = [(1 - dom[e]) % P for e in hexp]
        for m in range(1, 1 << n):
            b = m & -m
            i = b.bit_length() - 1
            r = m ^ b
            q[m] = (q[r] * np.uint64(vals[i])) % np.uint64(P)
            size[m] = size[r] + 1
            esum[m] = (esum[r] + hexp[i]) % ss
        masks = np.arange(1 << n, dtype=np.int64)
        groups = {}
        for j in range(n + 1):
            sel_j = size == j
            for s in range(ss):
                sel = sel_j & (esum == s)
                if sel.any():
                    groups[(j, s)] = (q[sel], masks[sel])
        return groups

    g1, g2 = half_tables(h1), half_tables(h2)

    def pairs(collect=None):
        pp = np.uint64(P)
        hits = []
        for (j1, s1), (q1, m1) in g1.items():
            for s2 in range(ss):
                g = g2.get((subsz - j1, s2))
                if g is None:
                    continue
                q2, m2 = g
                E = (-(s1 + s2)) % ss
                if E == 0:
                    continue
                if E == half:
                    a, ma, b, mb = q1, m1, q2, m2
                elif E < half:
                    sel = ((m1 >> (E - 1)) & 1).astype(bool)
                    if not sel.any():
                        continue
                    a, ma, b, mb = q1[sel], m1[sel], q2, m2
                else:
                    sel = ((m2 >> (E - half - 1)) & 1).astype(bool)
                    if not sel.any():
                        continue
                    a, ma, b, mb = q1, m1, q2[sel], m2[sel]
                c = np.uint64((1 - dom[E]) % P)
                vals = (a[:, None] * b[None, :]) % pp
                vals = (vals * c) % pp
                if collect is not None:
                    for t in collect:
                        for i, k in np.argwhere(
                                vals == np.uint64(t)):
                            hits.append((int(ma[i]), int(mb[k])))
                yield vals.ravel()
        pairs.hits = hits

    allv = np.concatenate(list(pairs()))
    total = len(allv)
    allv.sort()
    edge = np.nonzero(np.diff(allv))[0]
    starts = np.concatenate(([0], edge + 1))
    counts = np.diff(np.concatenate((starts, [total])))
    values = allv[starts]
    top = int(np.argmax(counts))
    M, vstar = int(counts[top]), int(values[top])
    i = np.searchsorted(values, P - 4)
    fib_m4 = int(counts[i]) if i < len(values) and \
        values[i] == P - 4 else 0
    del allv

    for _ in pairs(collect={4}):
        pass
    anat = Counter()
    for m1, m2 in pairs.hits:
        exps = [h1[i] for i in range(len(h1)) if (m1 >> i) & 1] + \
               [h2[i] for i in range(len(h2)) if (m2 >> i) & 1]
        E = (-sum(exps)) % ss
        pm1 = (P - 1 - dom[E]) % P
        for e in exps:
            pm1 = pm1 * ((P - 1 - dom[e]) % P) % P
        if E == half:
            anat['real'] += 1
        elif pm1 == 4:
            anat['both'] += 1
        else:
            anat['doubled'] += 1
    return total, M, vstar, fib_m4, dict(anat)


def main():
    t0 = time.time()
    t16, m16, v16, _, a16 = run_level(16)
    ok1 = (t16 == 1704 and m16 == 18 and v16 == 4 and
           a16 == {'doubled': 6, 'both': 8, 'real': 4})

    t32, m32, v32, fm4, a32 = run_level(32)
    ok2 = t32 == 77558760 and m32 == 5964 and m32 != 2674
    ok3 = (v32 == 4 and fm4 == 5908 and
           a32 == {'doubled': 5700, 'both': 256, 'real': 8})

    checks = [
        ("s=16 reproduction: M7 = 18 at v = 4, anatomy 6+8+4 "
         "(= stage 47)", ok1),
        (f"s=32 identity REFUTED: M15 = {m32:,} != 2,674 = L_max "
         f"(ratio {m32/2674:.2f}) on {t32:,} near-members", ok2),
        (f"s=32 localization CONFIRMED: argmax at v = 4, "
         f"fiber(-4) = {fm4:,}, anatomy 5700+256+8", ok3),
    ]
    fails = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        fails += not ok
    print(f"({time.time()-t0:.1f}s)")
    print("ALL PASS" if not fails else f"{fails} FAILURES")
    return fails


if __name__ == "__main__":
    sys.exit(main())
