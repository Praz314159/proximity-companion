"""
Experiment 17: the q=1 bucket landscape across (s, p) + the character spectrum.

For G = mu_s in F_p (s = 2^a, p = 1 mod s), r = s/2, q = 1:
  N(lambda) = #{r-subsets S of G : e_1(S) = lambda}   (exact, subset-sum DP, int64)

Per prime:
  maxN      : max_lambda N(lambda)
  M0        : structural ladder value C(s/2, r/2)
  pigeon    : C(s, r)/p
  conjratio : maxN / (M0 + pigeon)     -- conjecture says poly(s); growth in s kills it
  spec_max  : max_{tau != 0} |C_r(tau)| via FFT of N  (C_r(0) = C(s,r) checked)
  newton_bd : C(r + floor(sqrt(p)), r)  -- the flat-spectrum (Newton+Weil) bound
  flat_ok   : spec_max <= newton_bd ?

Sweep: s = 16 (sanity vs exp2b), s = 32 (dense sweep through the structural/pigeonhole
crossover p* ~ C(s,r)/M0 = 46706), s = 64 (moderate primes, pigeonhole regime,
including the Fermat prime 65537 whose subgroup is powers of 2 -- maximally
structured additive test case).
"""
import numpy as np
from math import comb, isqrt, log2
import sys

sys.path.insert(0, "/Users/prashanth/Desktop/Research/cryptography/proximity_explorations/useful_families")
from useful_families import subgroup, is_prime


def bucket_dist(p, s, r):
    G = subgroup(p, s)
    T = np.zeros((r + 1, p), dtype=np.int64)
    T[0, 0] = 1
    cnt = 0
    for g in G:
        cnt += 1
        for j in range(min(cnt, r), 0, -1):
            T[j] += np.roll(T[j - 1], g)
    assert T[r].sum() == comb(s, r), "DP mass check"
    return T[r]


def analyze(p, s, r, spectrum=True):
    N = bucket_dist(p, s, r)
    maxN = int(N.max())
    argmax = int(N.argmax())
    M0 = comb(s // 2, r // 2)
    pigeon = comb(s, r) / p
    ratio = maxN / (M0 + pigeon)
    out = dict(p=p, maxN=maxN, arg=argmax, M0=M0, pigeon=pigeon, ratio=ratio)
    if spectrum:
        C = np.fft.fft(N.astype(np.float64))
        assert abs(C[0].real - comb(s, r)) / comb(s, r) < 1e-9
        spec = np.abs(C[1:])
        B = isqrt(p)
        out.update(spec_max=float(spec.max()), spec_mean=float(spec.mean()),
                   newton=comb(r + B, r))
    return out


print("=== s = 16, r = 8 (sanity vs exp2b: p=193 bucket must be 102) ===")
for p in (17, 97, 113, 193, 241, 257, 353, 577):
    a = analyze(p, 16, 8)
    print(f"  p={p:>5}: maxN={a['maxN']:>6} (M0=70, pigeon={a['pigeon']:8.1f}) "
          f"ratio={a['ratio']:.3f}  spec_max={a['spec_max']:.3e} "
          f"newton_bd={a['newton']:.3e} flat_ok={a['spec_max'] <= a['newton']}")

print("\n=== s = 32, r = 16: dense sweep through crossover p* ~ 46706 ===")
print(f"{'p':>8} {'maxN':>10} {'pigeon':>12} {'M0':>6} {'ratio':>7} "
      f"{'specmax':>11} {'newton':>11} {'flat':>5}")
worst = (0, None)
ps = [p for p in range(33, 300000, 32) if is_prime(p)]
sel = ps[:40] + ps[40::7]          # dense at small p, sampled beyond
for p in sel:
    a = analyze(p, 32, 16)
    if a["ratio"] > worst[0]:
        worst = (a["ratio"], p)
    flag = " <-- worst so far" if worst[1] == p and a["ratio"] > 1.5 else ""
    if p < 2000 or a["ratio"] > 1.2 or p in (65537,) or sel.index(p) % 6 == 0:
        print(f"{p:>8} {a['maxN']:>10} {a['pigeon']:>12.1f} {a['M0']:>6} "
              f"{a['ratio']:>7.3f} {a['spec_max']:>11.3e} {a['newton']:>11.3e} "
              f"{str(a['spec_max'] <= a['newton'])[:1]:>5}{flag}")
print(f"  WORST conjecture ratio at s=32: {worst[0]:.3f} at p={worst[1]}")

print("\n=== s = 64, r = 32: pigeonhole regime + Fermat prime ===")
for p in [193, 449, 577, 641, 769, 1153, 3137, 12289, 40961, 65537, 114689,
          163841, 786433]:
    if not is_prime(p) or (p - 1) % 64 != 0:
        continue
    a = analyze(p, 64, 32)
    print(f"  p={p:>7}: maxN={a['maxN']:>16} pigeon={a['pigeon']:>16.3e} "
          f"ratio={a['ratio']:>7.3f} specmax={a['spec_max']:.3e} "
          f"newton={a['newton']:.3e} flat={a['spec_max'] <= a['newton']}")
