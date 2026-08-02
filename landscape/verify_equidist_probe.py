"""Stage 53 — the prime-field accumulation probe: value-map
coverage at KKH-sized primes (conj:badline-equidist, notes
sec:badline-conj; the empirical start of the character-sum module).

Measures |im A| over F_p for the shell value map A(R) = prod(1-r)
at (32,15,17), gamma = 1, at five good primes spanning the
transition p <-> N_inf = 275,247 (the characteristic-zero image
size, stage 49):

  p = 100,129 (Z/p = 45):  96,765 = 0.9664 p   -- 96.6% coverage,
      ABOVE the random-map (Poisson) prediction 1 - e^-2.749 = 0.936
  p = 299,969:            191,178 = 0.6373 p    (Poisson: 0.601)
  p = 1,000,033:          264,255 = 0.9601 N_inf
  p = 3,000,161:          269,753 = 0.9800 N_inf
  p = 10,000,481:         272,970 = 0.9917 N_inf

Reading: for p >> N_inf the char-0 image reduces NEAR-INJECTIVELY
(99.2% distinct at p = 10^7); for p < N_inf coverage exceeds the
random-map model. The conjecture's content is thereby factored:
(i) N_inf(s) grows exponentially, (ii) the measured
better-than-Poisson uniformity persists. Both are level-s/2-free
statements about the value variety — the character-sum module's
targets (design/character_sums.md).
"""
import sys
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import vanish  # noqa: E402

N_INF = 275247
PINS = {100129: 96765, 299969: 191178, 1000033: 264255,
        3000161: 269753, 10000481: 272970}


def image_size(p):
    dom = vanish.subgroup(p, 32)
    assert pow(dom[1], 16, p) == p - 1

    def half(hexp):
        n = len(hexp)
        q = np.zeros(1 << n, dtype=np.uint64)
        size = np.zeros(1 << n, dtype=np.int8)
        esum = np.zeros(1 << n, dtype=np.int16)
        q[0] = 1
        vals = [(1 - dom[e]) % p for e in hexp]
        for m in range(1, 1 << n):
            b = m & -m
            i = b.bit_length() - 1
            r = m ^ b
            q[m] = (q[r] * np.uint64(vals[i])) % np.uint64(p)
            size[m] = size[r] + 1
            esum[m] = (esum[r] + hexp[i]) % 32
        g = {}
        for j in range(n + 1):
            sj = size == j
            for s_ in range(32):
                sel = sj & (esum == s_)
                if sel.any():
                    g[(j, s_)] = q[sel]
        return g

    g1 = half(list(range(1, 16)))
    g2 = half(list(range(17, 32)))
    seen = np.zeros(p, dtype=bool)
    pp = np.uint64(p)
    for (j, s_), a in g1.items():
        b = g2.get((16 - j, (-s_) % 32))
        if b is None:
            continue
        outer = ((a[:, None] * b[None, :]) % pp).ravel()
        seen[outer.astype(np.int64)] = True
    return int(seen.sum())


def main():
    fails = 0
    prev_frac = 1.0
    for p, pin in PINS.items():
        im = image_size(p)
        frac = im / p
        ok = im == pin and frac < prev_frac
        prev_frac = frac
        tag = f"vs N_inf {im / N_INF:.4f}" if p > N_INF else \
            f"Poisson {1 - np.exp(-N_INF / p):.4f}"
        print(f"[{'PASS' if ok else 'FAIL'}] p = {p:>10,}: "
              f"|im A| = {im:,} = {frac:.4f} p  ({tag})")
        fails += not ok
    print("ALL PASS" if not fails else f"{fails} FAILURES")
    return fails


if __name__ == "__main__":
    sys.exit(main())
