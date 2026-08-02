"""Probe: the M1 character spectrum at levels 32 and 64 (exponent
campaign, step 2).

Step 1 (probe_m1_group) found |H_L| = 2^(L/4 - log2 L + 1) and, at
L = 32, a resonant quadruplet at |S|/total = 0.076. This probe:

  (1) L = 32: identifies the resonant characters structurally --
      order in the dyadic filtration, support, values on the
      generator atoms (exact, from the enumerated distribution);
  (2) L = 64: computes the FULL spectrum by character-weighted DP
      (the m8 increment is a per-slot constant, so each character's
      sum factorizes through the budget DP with unit-phase weights;
      2048 characters, batched numpy). GATE: the spectrum must
      reconstruct the S4-measured M1 count 3,013,418,648, and the
      trivial character must give the budget pair total
      3,049,510,275,016.
  (3) the correction-factor decomposition corr(L) =
      |H| * density: which characters carry it at each level, and
      how the resonant family scales 32 -> 64.
"""
import cmath
import math
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, '../..')
from probe_m1_group import alpha_law, group_order
from probe_membership import (all_skeletons, budget_parities,
                              target_atoms)

MEASURED = {32: (356_588, 31_788),
            64: (3_049_510_275_016, 3_013_418_648)}


def a8_rows(L, D):
    al = alpha_law(L)
    return {j: [int(D * x) % D for x in al[j]] for j in range(1, L)}


def h_group(L, D, rows):
    """Enumerate H (closure of the atom rows) and a generating list."""
    k = L // 4 - 1
    gens = [tuple(r) for r in rows.values() if any(r)]
    elems = {tuple([0] * k)}
    frontier = [tuple([0] * k)]
    while frontier:
        nxt = []
        for e in frontier:
            for g in gens:
                ne = tuple((e[c] + g[c]) % D for c in range(k))
                if ne not in elems:
                    elems.add(ne)
                    nxt.append(ne)
        frontier = nxt
    return sorted(elems), gens


def dual_reps(H, gens, D, k, rng):
    """Representative frequency vectors, one per character of H:
    distinct restrictions keyed by values on the generators."""
    reps = {}
    tries = 0
    while len(reps) < len(H) and tries < 4_000_000:
        hp = tuple(rng.integers(0, D, size=k))
        key = tuple(sum(a * b for a, b in zip(hp, g)) % D for g in gens)
        reps.setdefault(key, hp)
        tries += 1
    assert len(reps) == len(H), (len(reps), len(H))
    return list(reps.values())


# ---------------- L = 32: structural identification -----------------
def identify_32():
    L, D = 32, 8
    k = L // 4 - 1
    rows = a8_rows(L, D)
    dist = Counter()
    for sk in all_skeletons(L):
        for pi, eps, t2 in budget_parities(L, *sk):
            n = target_atoms(L, *sk, t2)
            v = [0] * k
            for j, cnt in n.items():
                if cnt:
                    r = rows[j % L]
                    for c in range(k):
                        v[c] = (v[c] + cnt * r[c]) % 8
            dist[tuple(v)] += 1
    total = sum(dist.values())
    H, gens = h_group(L, D, rows)
    rng = np.random.default_rng(7)
    reps = dual_reps(H, gens, D, k, rng)
    print(f"== L=32: resonant characters, structurally ==")
    spec = []
    for hp in reps:
        s = sum(cnt * cmath.exp(2j * cmath.pi
                                * sum(a * b for a, b in zip(hp, g)) / D)
                for g, cnt in dist.items())
        # character order: lcm of orders of its values on H
        ordc = 1
        for g in H:
            val = sum(a * b for a, b in zip(hp, g)) % D
            if val:
                ordc = max(ordc, D // math.gcd(val, D))
        spec.append((abs(s) / total, ordc, hp, s / total))
    spec.sort(reverse=True, key=lambda t: t[0])
    for mag, ordc, hp, val in spec[:8]:
        print(f"  |S|/total {mag:.4f}  order {ordc}  "
              f"S/total {val.real:+.4f}{val.imag:+.4f}i  h' {hp}")
    return spec


# ---------------- L = 64: character-weighted DP ----------------------
def spectrum_64():
    L, D = 64, 8
    half, k, lg = L // 2, L // 4 - 1, 6
    rows = a8_rows(L, D)
    H, gens = h_group(L, D, rows)
    print(f"\n== L=64: |H| = {len(H)}; building dual ==", flush=True)
    rng = np.random.default_rng(11)
    reps = dual_reps(H, gens, D, k, rng)
    nchar = len(reps)
    hp_arr = np.array(reps, dtype=np.int64)          # (nchar, k)
    row_arr = np.zeros((L, k), dtype=np.int64)       # atom j -> row
    for j in range(1, L):
        row_arr[j] = rows[j]
    # per-slot per-choice phase exponents mod D, for each character:
    #   P at slot e: increment -row[2e mod L]; H at e: -row[e]
    vmax = sum(2 * math.gcd(e, L) for e in range(1, half))
    phases = np.exp(2j * np.pi * np.arange(D) / D)
    # DP array: (T, pbar, vs, used, batch)
    batch = 64
    total_S = np.zeros(nchar, dtype=np.complex128)
    combos = []
    for sp in (0, 1):
        used_f = half - sp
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
                    combos.append((sp, T, pbar, vs, used_f, t2))
    for b0 in range(0, nchar, batch):
        hp_b = hp_arr[b0:b0 + batch]                 # (nb, k)
        nb = hp_b.shape[0]
        # phase exponent of -row[j] under each character in batch
        pexp = (-hp_b @ row_arr.T) % D               # (nb, L)
        wj = phases[pexp]                            # (nb, L) complex
        f = np.zeros((L, 2, vmax + 1, half + 1, nb),
                     dtype=np.complex128)
        f[0, 0, 0, 0, :] = 1.0
        for e in range(1, half):
            v = math.gcd(e, L)
            g = f.copy()
            wp = wj[:, (2 * e) % L]                  # P-choice weight
            wh = wj[:, e]                            # H-choice weight
            r = np.roll(f, 2 * e, axis=0)[:, ::-1]
            g[:, :, 2 * v:, 2:, :] += r[:, :, :vmax + 1 - 2 * v,
                                        :half - 1, :] * wp
            r = np.roll(f, e, axis=0)
            g[:, :, v:, 1:, :] += r[:, :, :vmax + 1 - v, :half, :] * wh
            f = g
        # leaf phases and final-state collection
        for sp, T, pbar, vs, used_f, t2 in combos:
            leaf = (((lg - 2 - sp) * row_arr[half] + row_arr[t2])
                    @ hp_b.T) % D                    # (nb,)
            total_S[b0:b0 + nb] += (f[T, pbar, vs, used_f, :]
                                    * phases[leaf])
        print(f"  batch {b0 // batch + 1}/"
              f"{(nchar + batch - 1) // batch} done", flush=True)
    return reps, total_S, H, gens


def main():
    spec32 = identify_32()
    reps, S, H, gens = spectrum_64()
    total, m1_meas = MEASURED[64]
    triv = None
    for i, hp in enumerate(reps):
        if all(sum(a * b for a, b in zip(hp, g)) % 8 == 0 for g in gens):
            triv = i
            break
    print(f"\ntrivial character sum: {S[triv].real:,.0f} "
          f"(budget pairs {total:,})")
    recon = S.sum().real / len(H)
    print(f"M1 reconstruction: {recon:,.1f} "
          f"(measured {m1_meas:,})  "
          f"delta {abs(recon - m1_meas):.1f}")
    mags = sorted((abs(s) / total for s in S), reverse=True)
    print(f"spectrum top 16: "
          + ", ".join(f"{x:.4f}" for x in mags[:16]))
    big = sum(1 for x in mags if x > 0.01)
    print(f"characters above 0.01: {big}; "
          f"sum of |S|/total over nontrivial: "
          f"{sum(mags[1:]):.3f}")
    corr = len(H) * (m1_meas / total)
    print(f"corr(64) = |H| * density = {corr:.3f}")


if __name__ == "__main__":
    main()
