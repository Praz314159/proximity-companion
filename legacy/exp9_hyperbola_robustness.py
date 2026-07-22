"""
Experiment 9: is the hyperbola invariant robust, and where do accidents live?

Two clean, verifiable measurements (no heuristics):

PART 1 (formula, exact). Clean ladder rungs q+1 = 2^t, r = s/2, balanced (delta = 1/2,
H2(r/s) = 1). Structural ratio
    ratioS(s,t) = (2^t/s) * log2 C(s/2^t, s/2^{t+1}).
Hypothesis H9a: ratioS -> 1 from below as s grows (structural SATURATES the hyperbola),
with gap ~ log2(B)/(2B), B = s/2^t. If so, accidents can add at most lower-order bits
in ratio -- the conjecture is asymptotically robust and accidents live in the constant.

PART 2 (enumeration, exact). At s = 16, clean rung q=1, r=s/2=8 (C(16,8) enumerable),
and a deeper non-clean rung (q=1, r=6) for a second data point, sweep primes p = 1 mod
s. For each: M_acc (max bucket), ratioA = Delta*log2 M_acc / H2(r/s), and the DEGENERACY
check M_acc / p (list vs field). Hypothesis H9b: every prime with ratioA > 1 is
degenerate (M_acc > p, i.e. list bigger than the field) -- so no accident beats the
hyperbola in the meaningful (list << field) regime. Records the largest NON-degenerate
ratioA as the real accident perturbation. (Larger s at the clean rung r=s/2 is not
enumerable -- C(32,16) ~ 6e8 -- and needs the ideal-lattice method; deferred.)
"""

import sys
from math import comb, log2

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from useful_families import buckets_fp, is_prime


def primes_1_mod_upto(s, lo, hi):
    out = []
    p = max(lo, s + 1)
    p += (1 - p) % s
    while p <= hi:
        if is_prime(p):
            out.append(p)
        p += s
    return out


# ---- PART 1: structural saturation (exact formula) --------------------------
print("PART 1: structural ratio at clean rungs r=s/2, q+1=2^t  (H2=1, delta=1/2)")
print(f"{'t':>2} {'s':>8} {'B=s/2^t':>9} {'log2 M':>9} {'Delta':>10} {'ratioS':>8} "
      f"{'gap*2B/log2B':>12}")
for t in (1, 2, 3):
    for a in range(t + 2, 22, 3):        # s = 2^a, need s/2 divisible by 2^t
        s = 1 << a
        B = s >> t
        if B < 2 or (B & 1):
            continue
        logM = log2(comb(B, B // 2))
        Delta = (1 << t) / s
        ratioS = Delta * logM
        gap = 1 - ratioS
        norm = gap * 2 * B / max(log2(B), 1e-9)
        print(f"{t:>2} {s:>8} {B:>9} {logM:>9.2f} {Delta:>10.2e} {ratioS:>8.5f} "
              f"{norm:>12.3f}")

# ---- PART 2: accident perturbation + degeneracy (exact enumeration) ----------
def H2(x):
    return 0.0 if x <= 0 or x >= 1 else -x * log2(x) - (1 - x) * log2(1 - x)

print("\nPART 2: accidents at s=16 (enumerable rungs)")
for r in (8, 6):
    s = 16
    q = 1
    h = H2(r / s)
    Delta = (q + 1) / s
    Mstruct = max(buckets_fp(97, s, r, q).values()) if False else comb(s // 2, r // 2)
    Mcross = 2 ** (h * s / (q + 1))
    print(f"\n s={s} q={q} r={r}: delta=1-r/s={1-r/s:.4f}, H2(r/s)={h:.4f}, "
          f"Delta={Delta:.4f}, M_struct={Mstruct}=2^{log2(Mstruct):.2f}, "
          f"structural ratioS={Delta*log2(Mstruct)/h:.4f}, M_cross={Mcross:.1f}")
    print(f"   {'p':>8} {'M_acc':>7} {'ratioA':>8} {'M_acc/p':>9} {'regime':>12}")
    best_nondeg = (0.0, None)
    for p in primes_1_mod_upto(s, s + 1, 4000):
        M = max(buckets_fp(p, s, r, q).values())
        ratioA = Delta * log2(M) / h
        degen = M > p
        if not degen and ratioA > best_nondeg[0]:
            best_nondeg = (ratioA, p)
        if ratioA > 1.0 or (not degen and M > Mstruct):
            print(f"   {p:>8} {M:>7} {ratioA:>8.4f} {M / p:>9.2f} "
                  f"{'DEGENERATE' if degen else 'meaningful':>12}"
                  f"{'  <-- beats' if ratioA > 1 else ''}")
    print(f"   -> largest NON-degenerate accident ratio: {best_nondeg[0]:.4f} "
          f"at p={best_nondeg[1]}  (hyperbola {'HOLDS' if best_nondeg[0] <= 1 else 'BEATEN'})")
