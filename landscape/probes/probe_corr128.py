"""Probe: corr(128) via the fold-pair parity family (exponent
campaign, step 4).

The resonant characters are fold-pair parity functionals: -1 exactly
on the atoms of a union of odd fold orbits {+-j, +-(L/2-j)}. On a
target C = prod (1-zeta^j)^{n_j} such a character evaluates to
(-1)^(sum of n_j over the orbit atoms) -- no frequency vector
needed: S(chi) is the budget DP with a sign weight on the orbit's
two H-slots and a leaf sign on t2.

  (1) GATE at L=64: the parity-weight DP must reproduce the known
      octet (|S|/total = 0.0896: 7 singles + the total), and the
      full family subgroup F (2^7 subset-parities) summed must
      account for corr(64) = 2.024 up to a small outside-F
      remainder (measured here).
  (2) L=128: singles (15), pairs (105), and the total, exactly;
      corr(128) assembled as 1 + family terms + higher products
      (higher products modeled from the 64-validated pattern;
      the honest error bar = the 64 outside-F remainder plus the
      modeling gap).
"""
import itertools
import math
import sys

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, '../..')

MEASURED_CORR64 = 2048 * 3_013_418_648 / 3_049_510_275_016


def orbits(L):
    """Odd fold orbits: for odd j in [3, L/4), the residue set
    {j, L/2-j, L-j, L/2+j} mod L; slot indices are {j, L/2-j}."""
    out = []
    for j in range(3, L // 4, 2):
        out.append((frozenset({j, L // 2 - j}),
                    frozenset({j, L // 2 - j, L - j, L // 2 + j})))
    return out


def parity_dp(L, slot_set, res_set):
    """S(chi) for the parity character of the given orbit-union:
    slot_set = H-slot indices weighted -1; res_set = t2 residues
    (mod L) weighted -1 in the leaf. Returns the exact signed sum
    over budget pairs (float64)."""
    half, lg = L // 2, int(math.log2(L))
    vmax = sum(2 * math.gcd(e, L) for e in range(1, half))
    f = np.zeros((L, 2, vmax + 1, half + 1), dtype=np.float64)
    f[0, 0, 0, 0] = 1.0
    for e in range(1, half):
        v = math.gcd(e, L)
        g = f.copy()
        r = np.roll(f, 2 * e, axis=0)[:, ::-1]
        g[:, :, 2 * v:, 2:] += r[:, :, :vmax + 1 - 2 * v, :half - 1]
        w = -1.0 if e in slot_set else 1.0
        r = np.roll(f, e, axis=0)
        g[:, :, v:, 1:] += w * r[:, :, :vmax + 1 - v, :half]
        f = g
    s = 0.0
    for sp in (0, 1):
        used = half - sp
        for pi in (0, 1):
            for T in range(L):
                for pbar in (0, 1):
                    eps_neg = (pbar + sp + pi) % 2 == 1
                    t2 = T if eps_neg else (T + half) % L
                    if t2 % L == 0:
                        continue
                    vs = half * (lg - 2) + math.gcd(t2, L) - half * sp
                    if not 0 <= vs <= vmax:
                        continue
                    w = -1.0 if (t2 % L) in res_set else 1.0
                    s += w * float(f[T, pbar, vs, used])
    return s


def family_values(L, max_order):
    """S(chi)/S(1) for all subset-parities of the odd fold orbits up
    to the given subset size (plus the empty set = trivial)."""
    obs = orbits(L)
    triv = parity_dp(L, frozenset(), frozenset())
    vals = {(): 1.0}
    for r in range(1, max_order + 1):
        for combo in itertools.combinations(range(len(obs)), r):
            ss = frozenset().union(*(obs[i][0] for i in combo))
            rs = frozenset().union(*(obs[i][1] for i in combo))
            vals[combo] = parity_dp(L, ss, rs) / triv
        print(f"  L={L}: subset size {r} done "
              f"({math.comb(len(obs), r)} characters)", flush=True)
    return vals, len(obs), triv


def main():
    # ---- gate at 64: full family subgroup F
    print("== L=64: family gate ==", flush=True)
    vals64, no, triv64 = family_values(64, 7)
    singles = [vals64[(i,)] for i in range(no)]
    total = vals64[tuple(range(no))]
    print(f"singles: {', '.join(f'{v:+.4f}' for v in singles)}")
    print(f"total (7-fold product): {total:+.4f}   "
          f"(known octet magnitude 0.0896)")
    fsum = sum(vals64.values())
    print(f"F-sum (all 2^7 subset parities): {fsum:.4f}")
    print(f"corr(64) exact: {MEASURED_CORR64:.4f}  "
          f"outside-F remainder: {MEASURED_CORR64 - fsum:+.4f}")

    # ---- 128: singles + pairs + total
    print("\n== L=128: family terms ==", flush=True)
    obs = orbits(128)
    n128 = len(obs)
    triv = parity_dp(128, frozenset(), frozenset())
    print(f"orbits: {n128}; trivial DP = 2^{math.log2(triv):.3f} "
          f"(budget pairs, expect 2^88.198)", flush=True)
    s_single = []
    for i in range(n128):
        v = parity_dp(128, obs[i][0], obs[i][1]) / triv
        s_single.append(v)
        print(f"  single {i} (j={3 + 2 * i}): {v:+.5f}", flush=True)
    ss = frozenset().union(*(o[0] for o in obs))
    rs = frozenset().union(*(o[1] for o in obs))
    v_total = parity_dp(128, ss, rs) / triv
    print(f"  total ({n128}-fold): {v_total:+.5f}", flush=True)
    s_pairs = {}
    for a, b in itertools.combinations(range(n128), 2):
        ssp = obs[a][0] | obs[b][0]
        rsp = obs[a][1] | obs[b][1]
        s_pairs[(a, b)] = parity_dp(128, ssp, rsp) / triv
    print(f"  pairs done ({len(s_pairs)}); "
          f"sum {sum(s_pairs.values()):+.4f}", flush=True)

    # ---- assemble corr(128)
    part = 1.0 + sum(s_single) + v_total + sum(s_pairs.values())
    # higher products: bound/model from the 64 pattern
    hi64 = sum(v for k, v in vals64.items()
               if isinstance(k, tuple) and 2 < len(k) < no)
    print(f"\n64's higher-product (size 3..{no - 1}) sum: {hi64:+.4f}")
    print(f"corr(128) partial (1 + singles + pairs + total): "
          f"{part:.4f}")
    print(f"corr(128) estimate incl. modeled higher products "
          f"and 64-scale remainder: {part + hi64:.3f} "
          f"(uncertainty ~ {abs(hi64) + 0.05:.2f})")


if __name__ == "__main__":
    main()
